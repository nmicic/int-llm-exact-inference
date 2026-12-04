"""Collect exact integer logits across a manifest. Model setup is outside the measurement study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENGINES = {"reference": ("width-oracle", "q16-ref"), "cpu": ("width-fast", "q16-fast"),
           "cached": ("width-gpu", "mixed"), "streamed": ("width-gpu", "stream-mixed")}


def id_file(path, ids):
    path.write_text(" ".join(map(str, ids)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--save-quality-logits", type=Path)
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("logit files use little-endian int64")
    if args.save_quality_logits:
        args.save_quality_logits.mkdir(exist_ok=True, parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INFER_", "Q16_FAST_"))}
    if args.engine in ("cached", "streamed"):
        env.update(INFER_GRAPH="1", INFER_PRECISION="mgwi-q16",
                   INFER_FAST="words,norm,attend,tables,cache,limbs")
    binary, mode = ENGINES[args.engine]
    cases = json.loads(args.cases.read_text())
    rows = []
    with tempfile.TemporaryDirectory() as work:
        prompt, teacher, logits = (Path(work) / x for x in ["prompt.ids", "teacher.ids", "logits.bin"])
        for case in cases:
            id_file(prompt, case["prompt"])
            if "targets" in case:
                id_file(teacher, case["targets"][:-1])
                steps = len(case["targets"]) - 1
                env["INFER_TEACHER_IDS"] = str(teacher)
            else:
                steps = case["steps"]
                env.pop("INFER_TEACHER_IDS", None)
            proc = subprocess.run([ROOT / "build" / binary, args.checkpoint, mode, prompt, str(steps),
                                   "1", "0", logits], env=env, text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(f"{case['id']}: {proc.stderr.strip()}\n{proc.stdout[-500:]}")
            data = logits.read_bytes()
            if len(data) != (steps + 1) * 32000 * 8:
                raise ValueError(f"{case['id']}: unexpected logit count")
            if args.save_quality_logits and "targets" in case:
                (args.save_quality_logits / (case["id"] + ".bin")).write_bytes(data)
            rows.append(dict(id=case["id"], prompt_tokens=len(case["prompt"]), rows=steps + 1,
                             sha256=hashlib.sha256(data).hexdigest()))
            if len(rows) % 8 == 0:
                print(args.engine, len(rows), flush=True)
    result = dict(engine=args.engine, manifest_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(), rows=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
