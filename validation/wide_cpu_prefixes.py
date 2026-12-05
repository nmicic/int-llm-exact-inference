"""Cross-check token tiles, causal attention and cache continuation against the serial wide oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = random.Random(16832)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for size in (1, 3, 15, 16, 17, 33, 65):
            ids = [rng.randrange(32000) for _ in range(size)]
            prompt = work / "prompt.ids"
            prompt.write_text(" ".join(map(str, ids)))
            labels = [rng.randrange(32000) for _ in range(3)]
            env = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
            forced = size in (3, 16, 33)
            if forced:
                target = work / "teacher.ids"
                target.write_text(" ".join(map(str, labels)))
                env["INFER_TEACHER_IDS"] = str(target)
            expected = None
            for engine in ("upstream", "cpu-digits", "cpu-digits-serial"):
                binary = ROOT / "build" / ("infer-cpu" if engine == "upstream" else "wide-cpu")
                out = work / "out.bin"
                subprocess.run([binary, args.checkpoint, engine, prompt, "3", "1", "0", out],
                               env=env, check=True, stdout=subprocess.DEVNULL)
                data = out.read_bytes()
                if len(data) != 4 * 32000 * 8 or (expected is not None and data != expected):
                    raise ValueError(f"{engine} disagrees with serial at {size} prompt positions")
                expected = data
            rows.append(dict(prompt_tokens=size, ids=ids, teacher_ids=labels if forced else None,
                             logits_sha256=hashlib.sha256(expected).hexdigest()))
            print(size, "identical", flush=True)
    args.output.write_text(json.dumps(dict(seed=16832, decode_steps=3, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
