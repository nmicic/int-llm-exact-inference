"""Re-run the Q16.48 GPU comparison against a CPU reference logit file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gold", type=Path, help="CPU upstream output for the selected prompt and eight decode steps")
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", choices=["map", "france"], default="map")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    expected = args.gold.read_bytes()
    if len(expected) != 9 * 32000 * 8:
        parser.error("unexpected CPU gold size")
    config = ["direct", "compact", "crt", "mixed"]
    rows = []
    env = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
    env["INFER_GRAPH"] = "1"
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "logits.bin"
        for order, modes in [("forward", config), ("reverse", reversed(config))]:
            for mode in modes:
                log = subprocess.check_output([ROOT / "build/infer-gpu", args.checkpoint, mode,
                    ROOT / "inference/prompts" / (args.prompt + ".ids"), "8", str(args.reps), str(args.warmups), out],
                    env=env, text=True)
                if out.read_bytes() != expected:
                    raise RuntimeError(f"{mode} differed from the CPU reference")
                pairs = [[float(x), float(y)] for x, y in re.findall(
                    r"^sample \d+ prefill_ms ([\d.]+) decode_ms ([\d.]+) steps 8$", log, re.M)]
                if len(pairs) != args.reps:
                    raise ValueError("incomplete timing data")
                rows.append(dict(order=order, mode=mode, prefill_decode_ms=pairs,
                    median_request_ms=statistics.median(sum(pair) for pair in pairs)))
                print(order, mode, round(rows[-1]["median_request_ms"], 3), flush=True)
    args.output.write_text(json.dumps(dict(prompt=args.prompt, prompt_tokens=len((ROOT / "inference/prompts" / (args.prompt + ".ids")).read_text().split()), decode_steps=8,
        logits_sha256=hashlib.sha256(expected).hexdigest(), logits_bytes=len(expected),
        warmups=args.warmups, reps=args.reps, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
