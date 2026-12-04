"""Verify the stored release evidence or four fresh exactness runs and their quality report."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from cases import SEED

ROOT = Path(__file__).resolve().parents[1]
PINNED_MANIFEST = "5edb8ee7c0994fa862088b93d229a9acec33941492e28e3f7b49b8a270fca056"


def load(path):
    return json.loads(path.read_text())


def verify(directory, quality_path):
    lanes = ["reference", "cpu", "cached", "streamed"]
    expected = [f"wiki-{i:02}" for i in range(32)] + [f"ids-{i:02}" for i in range(32)]
    base = None
    for lane in lanes:
        data = load(directory / (lane + ".json"))
        if data["engine"] != lane or data["manifest_sha256"] != PINNED_MANIFEST:
            raise ValueError(f"{lane}: engine or manifest differs")
        rows = data["rows"]
        if [row["id"] for row in rows] != expected:
            raise ValueError(f"{lane}: missing, reordered or duplicate cases")
        for i, row in enumerate(rows):
            if (row["rows"] != (24 if i < 32 else 2 + i % 4) or row["prompt_tokens"] < 1
                    or len(bytes.fromhex(row["sha256"])) != 32):
                raise ValueError(f"{lane}: invalid row {row['id']}")
        if base is None:
            base = rows
        else:
            for a, b in zip(base, rows):
                if a != b:
                    raise ValueError(f"{lane}: {a['id']} differs from the signed-128 reference")
    q = load(quality_path)
    if (q["manifest_sha256"] != PINNED_MANIFEST or q["windows"] != 32 or q["labels"] != 768
        or [r["id"] for r in q["rows"]] != expected[:32]):
        raise ValueError("incomplete or incompatible quality evidence")
    for a, b in zip(base, q["rows"]):
        if a["sha256"] != b["integer_sha256"] or a["rows"] != b["labels"]:
            raise ValueError(f"unverified quality logits at {a['id']}")
    count = sum(r["labels"] for r in q["rows"])
    means = {metric: sum(row[field] for row in q["rows"]) / count for metric, field in [
        ("bf16_nll", "bf16_nll_sum"), ("integer_nll", "integer_nll_sum"),
        ("bf16_top1_accuracy", "bf16_top1_correct"), ("integer_top1_accuracy", "integer_top1_correct"),
        ("top1_agreement", "top1_matches"), ("kl_bf16_to_integer", "kl_bf16_integer_sum")]}
    means.update(delta_nll=means["integer_nll"] - means["bf16_nll"],
                 bf16_ppl=math.exp(means["bf16_nll"]), integer_ppl=math.exp(means["integer_nll"]))
    if any(not math.isclose(q[key], value, rel_tol=1e-12, abs_tol=1e-14)
           for key, value in means.items()):
        raise ValueError("quality summary differs from its per-window scores")
    n = sum(r["rows"] for r in base)
    print(f"{len(base)} prompts, {n} vectors, {n * 32000:,} exact logits per engine; "
          f"{q['labels']} shared next-token labels; manifest seed {SEED}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/exactness")
    parser.add_argument("--quality", type=Path, default=ROOT / "results/quality.json")
    parser.add_argument("--cases", type=Path, help="optionally verify a regenerated manifest")
    args = parser.parse_args()
    if args.cases and hashlib.sha256(args.cases.read_bytes()).hexdigest() != PINNED_MANIFEST:
        parser.error("generated case manifest differs")
    verify(args.directory, args.quality)
