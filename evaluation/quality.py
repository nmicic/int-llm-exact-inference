"""Score identical WikiText-2 prefixes with BF16 and Q16.16."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers


def log_probs(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("logits", type=Path, help="directory written by integer.py --save-quality-logits")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    model = transformers.LlamaForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to(args.device).eval()
    rows = []
    with torch.inference_mode():
        for case in json.loads(args.cases.read_text()):
            if "targets" not in case:
                continue
            targets = np.asarray(case["targets"])
            num = len(targets)
            prefix = case["prompt"]
            common = prefix + case["targets"][:-1]
            pred = model(torch.tensor([common], device=args.device), use_cache=False).logits
            bf = pred[0, len(prefix) - 1:].float().cpu().numpy().astype(np.float64)
            data = (args.logits / (case["id"] + ".bin")).read_bytes()
            # The common logit interface widens Q16.16 to signed Q16.48 before export.
            fixed = np.frombuffer(data, dtype="<i8").reshape(num, 32000).astype(np.float64) * (2.0 ** -48)
            if bf.shape != fixed.shape or not np.isfinite(bf).all():
                raise RuntimeError("invalid logit matrix")
            b, q = log_probs(bf), log_probs(fixed)
            idx = np.arange(num)
            btop, qtop = bf.argmax(1), fixed.argmax(1)
            rows.append(dict(id=case["id"], parquet_row=case["row"], token_offset=case["offset"],
                prompt_tokens=len(prefix), labels=num, integer_sha256=hashlib.sha256(data).hexdigest(),
                bf16_nll_sum=float(-b[idx, targets].sum()), integer_nll_sum=float(-q[idx, targets].sum()),
                top1_matches=int((btop == qtop).sum()), bf16_top1_correct=int((btop == targets).sum()),
                integer_top1_correct=int((qtop == targets).sum()), kl_bf16_integer_sum=float((np.exp(b)*(b-q)).sum())))
    if not rows:
        raise RuntimeError("no labeled windows")
    count = sum(r["labels"] for r in rows)
    def mean(key):
        return sum(r[key] for r in rows) / count
    bn, qn = mean("bf16_nll_sum"), mean("integer_nll_sum")
    rng = np.random.default_rng(20261204)
    deltas = np.array([r["integer_nll_sum"] - r["bf16_nll_sum"] for r in rows])
    counts = np.array([r["labels"] for r in rows])
    draws = rng.integers(len(rows), size=(10000, len(rows)))
    interval = np.quantile(deltas[draws].sum(1) / counts[draws].sum(1), [.025, .975]).tolist()
    result = dict(manifest_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name()
        if args.device == "cuda" else None, windows=len(rows), labels=count, bf16_nll=bn, integer_nll=qn,
        delta_nll=qn-bn, delta_nll_paired_window_bootstrap_95pct=interval, bf16_ppl=float(np.exp(bn)),
        integer_ppl=float(np.exp(qn)), top1_agreement=mean("top1_matches"),
        bf16_top1_accuracy=mean("bf16_top1_correct"), integer_top1_accuracy=mean("integer_top1_correct"),
        kl_bf16_to_integer=mean("kl_bf16_integer_sum"), rows=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
