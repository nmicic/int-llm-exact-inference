"""Measure how far floating executions of the checkpoint differ from each other and from the fixed-point model.

`score` writes one file per machine. It holds token IDs of the held-out text, so it stays in the
work directory like the case manifest. `table` reads those files and writes the pairwise counts.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def log_probs(np, logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def score(args):
    import numpy as np
    import torch
    import transformers
    cases = [c for c in json.loads(args.cases.read_text()) if "targets" in c]
    labels = [t for c in cases for t in c["targets"]]
    result = dict(host=args.host, manifest_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
                  torch=str(torch.__version__), transformers=transformers.__version__, labels=labels, configs={})

    def record(name, rows):
        logits = np.concatenate(rows)
        scores = log_probs(np, logits)
        result["configs"][name] = dict(top=logits.argmax(1).tolist(),
                                       nll_sum=float(-scores[np.arange(len(labels)), labels].sum()))

    for config in args.configs:
        dtype, device = config.split(":")
        model = transformers.LlamaForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, dtype),
            attn_implementation="sdpa", local_files_only=True).to(device).eval()
        rows = []
        with torch.inference_mode():
            for case in cases:
                # Same alignment as quality.py: one causal pass over the prefix and all but the last label.
                ids = case["prompt"] + case["targets"][:-1]
                pred = model(torch.tensor([ids], device=device), use_cache=False).logits
                rows.append(pred[0, len(case["prompt"]) - 1:].float().cpu().numpy().astype(np.float64))
        record(config, rows)
        del model
    if args.logits:
        record("fixed-point", [np.frombuffer((args.logits / (c["id"] + ".bin")).read_bytes(), dtype="<i8")
                               .reshape(len(c["targets"]), 32000).astype(np.float64) * 2.0 ** -48 for c in cases])
    args.output.write_text(json.dumps(result) + "\n")


def table(args):
    configs, labels, manifest = {}, None, None
    for path in args.files:
        data = json.loads(path.read_text())
        if manifest not in (None, data["manifest_sha256"]):
            sys.exit("the files score different manifests")
        if not data["labels"] or (labels is not None and data["labels"] != labels):
            sys.exit(f"{path}: empty or inconsistent label sequence")
        manifest, labels = data["manifest_sha256"], data["labels"]
        for name, value in data["configs"].items():
            if len(value["top"]) != len(labels) or not math.isfinite(value["nll_sum"]):
                sys.exit(f"{path}: incomplete or non-finite scores for {name}")
            if name == "fixed-point":
                previous = configs.setdefault(name, value)
                if (previous["top"] != value["top"]
                        or not math.isclose(previous["nll_sum"], value["nll_sum"], rel_tol=1e-12)):
                    sys.exit("fixed-point scores differ between files")
            else:
                key = f"{data['host']} {name}"
                if key in configs:
                    sys.exit(f"{path}: duplicate configuration {key}")
                configs[key] = value
    names = list(configs)
    rows = [dict(configuration=a, nll_per_token=configs[a]["nll_sum"] / len(labels),
                 correct=sum(x == y for x, y in zip(configs[a]["top"], labels)),
                 equal_top_choices=[sum(x == y for x, y in zip(configs[a]["top"], configs[b]["top"])) for b in names])
            for a in names]
    print(f"{len(labels)} labels; top choices equal between each pair")
    print(f"{'':<4}{'configuration':<34}{'NLL/token':>10}{'correct':>9}  " + " ".join(f"{i:>4}" for i in range(len(names))))
    for i, row in enumerate(rows):
        print(f"{i:<4}{row['configuration']:<34}{row['nll_per_token']:>10.5f}{row['correct']:>9}  "
              + " ".join(f"{n:>4}" for n in row["equal_top_choices"]))
    if args.output:
        args.output.write_text(json.dumps(dict(manifest_sha256=manifest, labels=len(labels), rows=rows), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("score", help="score the 32 held-out windows with floating configurations on this host")
    p.add_argument("model", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--host", required=True, help="short name of this machine for the table")
    p.add_argument("--configs", nargs="+", default=["bfloat16:cpu", "float32:cpu"], help="DTYPE:DEVICE pairs")
    p.add_argument("--logits", type=Path, help="directory written by integer.py --save-quality-logits")
    p = sub.add_parser("table", help="print pairwise agreement from one or more score files")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", type=Path, help="also write the counts, without token IDs")
    args = parser.parse_args()
    (score if args.action == "score" else table)(args)


if __name__ == "__main__":
    main()
