"""Recompute the prefill comparison and wide CPU request medians from paired samples."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(path):
    return json.loads(path.read_text())


def groups(data, keys):
    grouped = defaultdict(list)
    for row in data["rows"]:
        pairs = row["prefill_decode_ms"]
        if len(pairs) != data["reps"] or any(len(p) != 2 or not all(
                math.isfinite(v) and v > 0 for v in p) for p in pairs):
            raise ValueError(f"invalid samples in {row}")
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def pool(rows, rounds, expected_sha=None):
    if sorted(r["round"] for r in rows) != list(range(1, rounds+1)):
        raise ValueError("missing or duplicate timing round")
    if expected_sha and any(r["logits_sha256"] != expected_sha for r in rows):
        raise ValueError("logit hash differs from freshly generated CPU oracle")
    pairs = [p for r in rows for p in r["prefill_decode_ms"]]
    return (statistics.median(p[0] for p in pairs), statistics.median(p[1] for p in pairs),
            statistics.median(sum(p) for p in pairs))


def check_gpu(path, gold, allow_missing_bf16=False):
    data = read(path)
    rows = groups(data, ["state_weights", "prompt_tokens", "method", "layout"])
    wins = original_wins = 0
    for kind in ("q16", "int16", "wide"):
        for n in (64, 256):
            for layout in ("cached", "streamed"):
                medians = []
                for method in ("crt", "limbs"):
                    row = rows.pop((kind, n, method, layout))
                    medians.append(pool(row, data["integer_rounds"], gold[f"{kind}-{n}.bin"])[0])
                    if any(r["device_setup_delta_bytes"] <= 0 for r in row):
                        raise ValueError("invalid device memory sample")
                crt, limbs = medians
                wins += limbs < crt
                if kind != "wide" or layout != "streamed":
                    original_wins += limbs < crt
                print(f"{kind:5} {n:3} {layout:8}   CRT {crt:6.2f}   limbs {limbs:6.2f} ms prefill")
    for n in (64, 256):
        key = ("bf16", n, "pytorch", "graph")
        if not allow_missing_bf16 or key in rows:
            pool(rows.pop(key), 1)
    if rows:
        raise ValueError(f"unexpected GPU rows: {list(rows)}")
    print(f"Byte limbs won {wins}/12 prefill comparisons ({original_wins}/10 in the earlier matrix).")


def check_cpu(path, gold):
    data = read(path)
    rows = groups(data, ["engine", "prompt_tokens", "decode_steps"])
    for n, steps, filename in [(64, 32, "wide-64-32.bin"), (256, 8, "wide-256.bin")]:
        for engine in ("cpu-digits", "cpu-digits-serial", "pytorch-bf16"):
            group = rows.pop((engine, n, steps))
            needed = None if engine == "pytorch-bf16" else gold[filename]
            pre, dec, request = pool(group, data["rounds"], needed)
            print(f"{engine:18} {n}+{steps}   prefill {pre:.2f}   decode/step {dec/steps:.2f}   request {request:.2f} ms")
    if rows:
        raise ValueError(f"unexpected CPU rows: {list(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, default=RESULTS / "prefill-methods.json")
    parser.add_argument("--cpu", type=Path, default=RESULTS / "wide-cpu-methods.json")
    parser.add_argument("--oracles", type=Path, default=RESULTS / "wide-cpu-oracles.json")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--allow-missing-bf16", action="store_true",
                        help="also accept a prefill_methods.py run collected without --bf16")
    args = parser.parse_args()
    gold = read(args.oracles)
    check_gpu(args.gpu, gold, args.allow_missing_bf16)
    if not args.gpu_only:
        check_cpu(args.cpu, gold)
