"""Measure batched and token-major wide CPU inference against the same CPU gold and PyTorch BF16."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from prefill_methods import PROMPTS, ROOT, parse_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mgw", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", default=2, type=int)
    parser.add_argument("--reps", default=3, type=int)
    parser.add_argument("--warmups", default=1, type=int)
    args = parser.parse_args()
    if min(args.rounds, args.reps) < 1 or args.warmups < 0:
        parser.error("invalid repetition counts")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
    rows = []
    with tempfile.TemporaryDirectory() as work:
        dump = Path(work) / "logits.bin"
        for size, steps, filename in [(64, 32, "wide-64-32.bin"), (256, 8, "wide-256.bin")]:
            gold = (args.gold / filename).read_bytes()
            if len(gold) != (steps + 1) * 32000 * 8:
                raise ValueError(f"{filename}: unexpected CPU gold size")
            modes = ["cpu-digits", "cpu-digits-serial", "pytorch-bf16"]
            for index in range(args.rounds):
                for mode in modes if index % 2 == 0 else reversed(modes):
                    if mode == "pytorch-bf16":
                        cmd = [sys.executable, ROOT / "inference/float_bench.py", args.bf16, PROMPTS[size],
                            "--device", "cpu", "--steps", str(steps), "--reps", str(args.reps),
                            "--warmups", str(args.warmups), "--logits", dump]
                    else:
                        cmd = [ROOT / "build/wide-cpu", args.mgw, mode, PROMPTS[size], str(steps), str(args.reps),
                               str(args.warmups), dump]
                    log = subprocess.check_output(cmd, env=clean, text=True)
                    data = dump.read_bytes()
                    if mode != "pytorch-bf16" and data != gold:
                        raise ValueError(f"{size}+{steps}, {mode}: CPU gold mismatch")
                    row = dict(engine=mode, prompt_tokens=size, decode_steps=steps, round=index+1,
                        prefill_decode_ms=parse_samples(log, steps, args.reps), logits_sha256=hashlib.sha256(data).hexdigest())
                    if mode != "pytorch-bf16":
                        layout = re.search(r"^wide_digit_vnni (\d+) threads (\d+) projection_weights (\d+) "
                            r"tail_entries (\d+) projection_layout_bytes (\d+)$", log, re.M)
                        if not layout:
                            raise ValueError("missing packing census")
                        row["packing"] = dict(zip(("vnni","threads","weights","tail","bytes"), map(int,layout.groups())))
                    rows.append(row)
                    print(size, steps, index+1, mode, flush=True)
    args.output.write_text(json.dumps(dict(rounds=args.rounds, warmups=args.warmups,
        reps=args.reps, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
