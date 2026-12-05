"""Measure resident single-request inference with paired prefill/decode samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "64+32": ("inference/prompts/map.ids", 32, "5dc887b93bc1a8591e1076a7840b923e6a43db842e6ac60e4175b06caf148589"),
    "256+8": ("inference/width_prompts/map256.ids", 8, "13596dce149df4fd45a89ba35160d7c2988ac8bb51820f87fcb7b09ba4d0ff14"),
    "64+8": ("inference/prompts/map.ids", 8, "3e89ae0a187b002c228571cd47dcaeb6729fd29d42f1df2c1dbd693dd7b0c0ed"),
    "6+8": ("inference/prompts/france.ids", 8, "dddcc43a87ae2f07d1d90f408fcad7a19ad4c1e48e932f85022cc0cef682f5f4"),
}
FLAGS = "words,norm,attend,tables,cache"
FLOAT = {"bf16": "bfloat16", "fp32": "float32"}  # PyTorch controls; fp32 checks the choice of bf16
MODES = {"cpu": ["packed", "plain", "reference", "bf16", "fp32"],
         "cuda": ["cached", "streamed", "crt", "stream-crt", "original", "direct", "bf16", "fp32"]}


def measure(args, case, engine, dump):
    prompt, steps, gold = CASES[case]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INFER_", "Q16_FAST_"))}
    if engine in FLOAT:
        cmd = [sys.executable, ROOT / "inference/float_bench.py", args.model, ROOT / prompt, "--device",
               args.device, "--dtype", FLOAT[engine], "--steps", str(steps), "--reps", str(args.reps),
               "--warmups", str(args.warmups), "--logits", dump]
        if args.device == "cuda":
            cmd.append("--reuse-io")
    else:
        if args.device == "cpu":
            binary, mode = ("width-oracle", "q16-ref") if engine == "reference" else ("width-fast", "q16-fast")
            if engine == "plain":
                env["Q16_FAST_WIDTH"] = "16"
        else:
            binary = "width-gpu"
            mode = {"streamed": "stream-mixed", "stream-crt": "stream-mixed", "direct": "direct"}.get(engine, "mixed")
            env.update(INFER_PRECISION="mgwi-q16", INFER_GRAPH="1")
            if engine != "original":
                env["INFER_FAST"] = FLAGS + (",limbs" if engine in ("cached", "streamed") else "")
        cmd = [ROOT / "build" / binary, args.checkpoint, mode, ROOT / prompt, str(steps),
               str(args.reps), str(args.warmups), dump]
    log = subprocess.check_output(cmd, text=True, env=env)
    pairs = [[float(x), float(y)] for x, y in re.findall(
        rf"^sample \d+ prefill_ms ([\d.]+) decode_ms ([\d.]+) steps {steps}$", log, re.M)]
    if len(pairs) != args.reps or dump.stat().st_size != (steps + 1) * 32000 * (4 if engine in FLOAT else 8):
        raise ValueError(f"{engine}: incomplete measurements")
    digest = hashlib.sha256(dump.read_bytes()).hexdigest()
    if engine not in FLOAT and digest != gold:
        raise ValueError(f"{engine}: integer logit mismatch")
    memory = re.search(r"^device_setup_delta_bytes (\d+)", log, re.M)
    return dict(case=case, engine=engine, prefill_decode_ms=pairs, logits_sha256=digest,
                median_request_ms=statistics.median(sum(pair) for pair in pairs),
                device_setup_delta_bytes=int(memory[1]) if memory else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=MODES)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=["64+32", "256+8"])
    parser.add_argument("--engines", nargs="+")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    modes = args.engines or (["packed", "bf16"] if args.device == "cpu" else ["cached", "streamed", "bf16"])
    if any(m not in MODES[args.device] for m in modes) or min(args.reps, args.rounds) < 1 or args.warmups < 0:
        parser.error("check engine names and repeat counts")
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for index in range(args.rounds):
            for case in args.cases:
                for mode in modes if index % 2 == 0 else reversed(modes):
                    row = measure(args, case, mode, Path(work) / "out.bin")
                    rows.append(dict(round=index + 1, **row))
                    print(index + 1, case, mode, round(row["median_request_ms"], 3), flush=True)
    args.output.write_text(json.dumps(dict(device=args.device, reps=args.reps, warmups=args.warmups,
        rounds=args.rounds, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
