"""Measure CRT and byte-limb prefill, with a CPU oracle for each checkpoint and state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FLAGS = "words,norm,attend,tables,cache"
PROMPTS = {64: ROOT / "inference/prompts/map.ids", 256: ROOT / "inference/width_prompts/map256.ids"}


def parse_samples(log, steps, reps):
    pattern = rf"^sample \d+ prefill_ms ([\d.]+) decode_ms ([\d.]+) steps {steps}$"
    pairs = [[float(x), float(y)] for x, y in re.findall(pattern, log, re.M)]
    if len(pairs) != reps:
        raise ValueError(f"expected {reps} timing pairs, received {len(pairs)}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mgw", type=Path)
    parser.add_argument("mgwi", type=Path)
    parser.add_argument("gold", type=Path, help="directory with {wide,int16,q16}-{64,256}.bin reference files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bf16", type=Path, help="optional PyTorch BF16 model directory")
    parser.add_argument("--rounds", default=2, type=int)
    parser.add_argument("--reps", default=5, type=int)
    parser.add_argument("--warmups", default=2, type=int)
    args = parser.parse_args()
    if min(args.rounds, args.reps) < 1 or args.warmups < 0:
        parser.error("invalid repetition counts")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
    rows = []
    with tempfile.TemporaryDirectory() as work:
        dump = Path(work) / "logits.bin"
        for shape, prompt in PROMPTS.items():
            for kind in ("wide", "int16", "q16"):
                gold = (args.gold / f"{kind}-{shape}.bin").read_bytes()
                if len(gold) != 9 * 32000 * 8:
                    raise ValueError(f"invalid {kind}-{shape} oracle length")
                model = args.mgw if kind == "wide" else args.mgwi
                binary = ROOT / "build" / ("infer-gpu" if kind == "wide" else "width-gpu")
                modes = [("crt", "cached"), ("limbs", "cached"), ("crt", "streamed"), ("limbs", "streamed")]
                for index in range(args.rounds):
                    for method, layout in modes if index % 2 == 0 else reversed(modes):
                        env = dict(clean, INFER_GRAPH="1")
                        options = []
                        if kind == "q16":
                            env["INFER_PRECISION"] = "mgwi-q16"
                            options.append(FLAGS)
                        if method == "limbs":
                            options.append("limbs")
                        if options:
                            env["INFER_FAST"] = ",".join(options)
                        backend = "mixed" if layout == "cached" else "stream-mixed"
                        cmd = [binary, model, backend, prompt, "8", str(args.reps), str(args.warmups), dump]
                        log = subprocess.check_output(cmd, env=env, text=True)
                        if dump.read_bytes() != gold:
                            raise ValueError(f"logits differ: {kind}, {shape}, {method}, {layout}")
                        pairs = parse_samples(log, 8, args.reps)
                        memory = re.search(r"^device_setup_delta_bytes (\d+)$", log, re.M)
                        if memory is None:
                            raise ValueError("device memory counter missing")
                        rows.append(dict(state_weights=kind, prompt_tokens=shape, method=method, layout=layout,
                            round=index + 1, prefill_decode_ms=pairs, device_setup_delta_bytes=int(memory[1]),
                            logits_sha256=hashlib.sha256(gold).hexdigest()))
                print(kind, shape, "checked all four configurations", flush=True)
            if args.bf16:
                log = subprocess.check_output([sys.executable, ROOT / "inference/float_bench.py", args.bf16,
                    prompt, "--steps", "8", "--warmups", str(args.warmups), "--reps", str(args.reps),
                    "--reuse-io", "--logits", dump], text=True, env=clean)
                rows.append(dict(state_weights="bf16", prompt_tokens=shape, method="pytorch", layout="graph",
                    round=1, prefill_decode_ms=parse_samples(log, 8, args.reps),
                    logits_sha256=hashlib.sha256(dump.read_bytes()).hexdigest()))
    args.output.write_text(json.dumps(dict(decode_steps=8, reps=args.reps, warmups=args.warmups,
        integer_rounds=args.rounds, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
