"""Check teacher-forced logits against independent prefills of the same prefixes."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ROW_BYTES = 32000 * 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        prompt, out, labels = (directory / f for f in ["prompt.ids", "out.bin", "labels.ids"])
        prefix, continuation = [1, 450, 7483], [42, 314]
        labels.write_text(" ".join(map(str, continuation)))
        def run(ids, steps, env):
            prompt.write_text(" ".join(map(str, ids)))
            subprocess.run([ROOT / "build/width-oracle", args.checkpoint, "q16-ref", prompt, str(steps),
                            "1", "0", out], env=env, check=True, stdout=subprocess.DEVNULL)
            return out.read_bytes()
        forced = run(prefix, 2, dict(clean_env, INFER_TEACHER_IDS=str(labels)))
        for i in range(3):
            independent = run(prefix + continuation[:i], 1, clean_env)
            if forced[i * ROW_BYTES:(i + 1) * ROW_BYTES] != independent[:ROW_BYTES]:
                raise ValueError(f"teacher-forced logit index {i} does not match the independent prefix")
        print("All three teacher-forced positions match a fresh prefill.")


if __name__ == "__main__":
    main()
