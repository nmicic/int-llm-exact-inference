"""Summarize one graph-replayed request from the CUDA 12.8 CUPTI injection sample's text trace."""

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, namedtuple
from pathlib import Path

Event = namedtuple("Event", "begin end name correlation")
Copy = namedtuple("Copy", "begin end direction size correlation")
EVENT = re.compile(r'\[ (\d+), (\d+) \].*?"([^"]+)".*?correlationId (\d+)')
COPY = re.compile(r'MEMCPY "(\w+)" \[ (\d+), (\d+) \].*?size (\d+),.*?correlationId (\d+)')


def parse(path):
    runtime, kernels, copies = {}, [], []
    with path.open() as trace:
        for line in trace:
            if line.startswith(("RUNTIME [", "CONCURRENT_KERNEL [")):
                start, end, name, corr = EVENT.search(line).groups()
                event = Event(int(start), int(end), name, int(corr))
                if line.startswith("RUNTIME"):
                    runtime[event.correlation] = event
                else:
                    kernels.append(event)
            elif line.startswith(('MEMCPY "HtoD"', 'MEMCPY "DtoH"')):
                direction, start, end, size, corr = COPY.match(line).groups()
                copies.append(Copy(int(start), int(end), direction, int(size), int(corr)))
    return runtime, kernels, sorted(copies)


def projections(kernels, launches):
    ids = {e.correlation for e in launches}
    counts = Counter(k.name for k in kernels if k.correlation in ids)
    prefixes = ("tensorop", "direct_q16", "gemvx", "reconstruct_folded", "encode_folded",
                "direct_words", "limb_inputs", "limb_combine", "limb_weights")
    return {
        "graph_kernels": sum(counts.values()),
        "selected_kernel_launches": {k: counts[k] for k in sorted(counts) if any(s in k for s in prefixes)},
    }


def summarize(path, steps):
    runtime, kernels, copies = parse(path)
    launches = sorted(e for e in runtime.values() if e.name.startswith("cudaGraphLaunch"))
    if steps < 1 or len(launches) != steps + 1:
        raise ValueError(f"{path} expected one request containing {steps + 1} graph replays")
    first = launches[0].begin
    reads = [c for c in copies if c.direction == "DtoH" and c.begin >= first]
    writes = [c for c in copies if c.direction == "HtoD"]
    if [c.size for c in reads] != [32000 * 4] * (steps + 1):
        raise ValueError(f"{path} expected a full vocabulary download after each step")
    prefill_input = max((c for c in writes if c.end <= first), default=None)
    feedback = [c for c in writes if first <= c.begin < reads[-1].end]
    if prefill_input is None or len(feedback) != steps:
        raise ValueError(f"{path} unexpected token transfers")
    gap_us = []
    syncs = [e for e in runtime.values() if e.name.startswith("cudaStreamSynchronize")]
    for read, write in zip(reads, feedback):
        output_api, input_api = runtime[read.correlation], runtime[write.correlation]
        host_ready = output_api.end
        if "Async" in output_api.name:
            # PyTorch's blocking tensor copy issues an async transfer and waits on its stream.
            waits = [e for e in syncs if host_ready <= e.begin and read.end <= e.end <= input_api.begin]
            if len(waits) != 1:
                raise ValueError(f"{path} could not isolate the host wait for logits")
            host_ready = waits[0].end
        if not read.end <= host_ready <= input_api.begin:
            raise ValueError(f"{path} token transfer preceded completion of the previous logit copy")
        gap_us.append((input_api.begin - host_ready) / 1000)
    return {
        "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "graph_replays": len(launches),
        "prefill": projections(kernels, launches[:1]),
        "decode": projections(kernels, launches[1:]),
        "prefill_token_upload_bytes": prefill_input.size,
        "decode_token_upload_bytes": [c.size for c in feedback],
        "logit_downloads": len(reads),
        "bytes_per_logit_download": reads[0].size,
        "median_logit_device_copy_us": statistics.median((c.end - c.begin) / 1000 for c in reads),
        "host_feedback_gap_us": gap_us,
        "median_host_feedback_gap_us": statistics.median(gap_us),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("integer", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    result = {
        k: summarize(p, args.steps)
        for k, p in (("integer", args.integer), ("bf16-reuse", args.bf16))
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
