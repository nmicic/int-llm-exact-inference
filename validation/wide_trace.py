"""Summarize profiled Q16.48 projection time by graph replay and kernel family."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from dispatch import parse


def family(name):
    for fragment, label in [("tensorop", "int8_gemm"), ("wide_project", "direct_projection"),
                            ("limb_combine", "combine"), ("reconstruct_folded", "combine"),
                            ("limb_inputs", "encode"), ("encode_folded", "encode")]:
        if fragment in name:
            return label
    return "other"


def summary(path):
    runtime, kernels, _ = parse(path)
    launches = sorted(event for event in runtime.values() if event.name.startswith("cudaGraphLaunch"))
    if len(launches) != 9:
        raise ValueError(f"{path.name}: expected one prefill and eight decode replays")
    per_graph = []
    for launch in launches:
        sums = defaultdict(int)
        counts = defaultdict(int)
        for k in kernels:
            if k.correlation == launch.correlation:
                key = family(k.name)
                sums[key] += k.end - k.begin
                counts[key] += 1
        per_graph.append(dict(kernel_us={k: v / 1000 for k, v in sums.items()}, counts=dict(counts)))
    if per_graph[0]["counts"].get("int8_gemm") != 154 or any(
            r["counts"].get("direct_projection") != 155 for r in per_graph[1:]):
        raise ValueError(f"{path.name}: incomplete projection dispatch")
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), prefill=per_graph[0], decode=per_graph[1:],
        median_decode_projection_ms=statistics.median(r["kernel_us"]["direct_projection"]
                                                       for r in per_graph[1:]) / 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    traces = {f"{m}-{n}": summary(args.directory / f"{m}-{n}.trace") for n in (64, 256) for m in ("crt","limbs")}
    args.output.write_text(json.dumps(traces, indent=2) + "\n")
