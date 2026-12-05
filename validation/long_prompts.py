"""Compare the optimized Q16.16 engines with the signed-128 reference on prompts longer than the release manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENGINES = {"cpu": ("width-fast", "q16-fast"), "cached": ("width-gpu", "mixed"), "streamed": ("width-gpu", "stream-mixed")}
SEED = 20261205


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["cpu"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[257, 511, 512, 1000, 2047])
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1 or min(args.lengths) < 1 or max(args.lengths) + args.steps > 2048:
        parser.error("prompt tokens plus decode steps must fit 2048 positions")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("INFER_", "Q16_FAST_"))}
    rng = random.Random(SEED)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        prompt, out = Path(work) / "prompt.ids", Path(work) / "out.bin"
        for length in args.lengths:
            prompt.write_text(" ".join(str(rng.randrange(32000)) for _ in range(length)) + "\n")
            expected = None
            for engine in ["reference", *args.engines]:
                binary, mode = ENGINES.get(engine, ("width-oracle", "q16-ref"))
                env = dict(clean)
                if binary == "width-gpu":
                    env.update(INFER_GRAPH="1", INFER_PRECISION="mgwi-q16", INFER_FAST="words,norm,attend,tables,cache,limbs")
                out.unlink(missing_ok=True)
                subprocess.run([ROOT / "build" / binary, args.checkpoint, mode, prompt, str(args.steps), "1", "0", out],
                               env=env, check=True, stdout=subprocess.DEVNULL)
                data = out.read_bytes()
                if len(data) != (args.steps + 1) * 32000 * 8 or (expected is not None and data != expected):
                    raise ValueError(f"{engine} disagrees with the reference at {length} prompt positions")
                if expected is None:
                    expected = data
            rows.append(dict(prompt_tokens=length, decode_steps=args.steps, engines=args.engines,
                             prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest(),
                             logits_sha256=hashlib.sha256(expected).hexdigest()))
            print(length, "identical", flush=True)
    args.output.write_text(json.dumps(dict(seed=SEED, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
