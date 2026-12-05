"""Generate a greedy continuation of raw text with the two-byte MGWI or original Q16.48 MGW checkpoint."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--engine", choices=["cpu", "cuda", "cuda-stream", "wide-cpu", "wide-cuda", "wide-cuda-stream"],
                        default="cpu", help="wide-* engines expect a Q16.48 MGW")
    parser.add_argument("--decode-steps", type=int, default=16,
                        help="additional KV-cached steps after the first prediction")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = [1] + tok.encode(args.prompt, add_special_tokens=False).ids
    if args.decode_steps < 1 or len(ids) + args.decode_steps > 2048:
        parser.error("use at least one decode step and at most 2048 total positions")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INFER_", "Q16_FAST_"))}
    if args.engine == "cpu":
        binary, mode = "width-fast", "q16-fast"
    elif args.engine == "wide-cpu":
        binary, mode = "wide-cpu", "cpu-digits"
    else:
        mode = "stream-mixed" if args.engine.endswith("-stream") else "mixed"
        env["INFER_GRAPH"] = "1"
        if args.engine.startswith("wide-"):
            binary = "infer-gpu"
            env["INFER_FAST"] = "limbs"
        else:
            binary = "width-gpu"
            env.update(INFER_PRECISION="mgwi-q16", INFER_FAST="words,norm,attend,tables,cache,limbs")
    with tempfile.TemporaryDirectory() as work:
        prompt = Path(work) / "prompt.ids"
        prompt.write_text(" ".join(map(str, ids)))
        out = subprocess.check_output([ROOT / "build" / binary, args.checkpoint, mode, prompt,
                                      str(args.decode_steps), "1", "0"], env=env, text=True)
    generated = next(line for line in out.splitlines() if line.startswith("tokens ")).split()[1:]
    result = list(map(int, generated))
    if 2 in result:
        result = result[:result.index(2)]
    print(tok.decode(result))


if __name__ == "__main__":
    main()
