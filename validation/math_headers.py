"""Compare the math headers in the three inference sources and run their pinned determinism gate."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--upstream", type=Path, default=root / "vendor/int-llm")
    parser.add_argument("--q16", type=Path, help="optional int-llm-q16-16 checkout")
    parser.add_argument("--ladder", type=Path, default=root / "vendor/precision-ladder")
    parser.add_argument("--device-header", type=Path)
    args = parser.parse_args()
    sources = {"upstream": args.upstream, "ladder": args.ladder / "src/llama"}
    if args.q16:
        sources["q16"] = args.q16 / "src"
    for name, folder in sources.items():
        print(name, hashlib.sha256((folder / "fp_math.h").read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        driver = d / "fp_determinism.c"
        driver.write_bytes((args.upstream / driver.name).read_bytes())
        golden = args.upstream / "tests/determinism_golden.txt"
        for backend in ("native", "portable"):
            streams = set()
            flags = ["-DFP_MATH_WITH_STDIO", "-DFP_MATH_INT128_ALIASES"]
            if backend == "portable":
                flags.append("-DFP_MATH_FORCE_PORTABLE")
            cc = os.environ.get("CC", "cc")
            for name, folder in sources.items():
                header = folder / "fp_math.h"
                streams.add(subprocess.check_output([cc, "-E", "-P", "-x", "c", *flags, header]))
                binary = d / "determinism"
                subprocess.run(
                    [cc, "-std=c11", "-O3", "-fwrapv", *flags, "-I", folder, driver, "-o", binary],
                    check=True,
                )
                subprocess.run([binary, golden], check=True, stdout=subprocess.DEVNULL)
            if len(streams) != 1:
                raise ValueError(f"{backend} preprocessed headers differ")
            print(backend, "identical preprocessed headers, golden", golden.read_text().strip())
        if args.device_header:
            generated = d / "device_math.cuh"
            subprocess.run(
                [sys.executable, root / "inference/device_math.py", args.upstream / "fp_math.h", generated],
                check=True,
            )
            if generated.read_bytes() != args.device_header.read_bytes():
                raise ValueError("compiled CUDA header differs from the upstream-generated copy")
            print("CUDA header", hashlib.sha256(generated.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
