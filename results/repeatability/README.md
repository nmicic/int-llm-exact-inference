# Repeat measurements on the release hardware

These runs used fresh builds of commit `b01cd4025d9603efea831590a9dcf1c238b6edb7` on the same Ryzen 7 7700 and RTX 5090 as the original measurements. A contributor to the integer kernels regenerated the references and collected the samples. They establish repeatability on those machines. [Original measurements](../../RESULTS.md) · [Hardware and commands](../../docs/REPRODUCE.md)

The three numbered files per device are separate sessions. Each engine ran twice per shape, with the engine order reversed in the second round. Each process warmed up twice and timed five requests. Pool the 30 paired samples for each engine and shape. Add prefill and decode within each request before taking the median. This example reproduces the cached-GPU 64+32 ratio from the repository root.

```sh
python3 - <<'PY'
import json
from pathlib import Path
from statistics import median

samples = {"bf16": [], "cached": []}
for path in sorted(Path("results/repeatability").glob("rtx5090-[123].json")):
    for row in json.loads(path.read_text())["rows"]:
        if row["case"] == "64+32" and row["engine"] in samples:
            samples[row["engine"]].extend(p + d for p, d in row["prefill_decode_ms"])
assert all(len(value) == 30 for value in samples.values())
print(round(median(samples["bf16"]) / median(samples["cached"]), 3))
PY
```

The two `other-prompts` files use the 64-token prefixes `wiki-05`, `wiki-13` and `ids-24` from the exactness manifest, with 32 greedy decode steps and the same two-order timing protocol. Those runs measured timing only. The twelve CRT and byte-limb pairs were repeated with the same-format CPU reference for each layout. [Prompt manifest generator](../../evaluation/cases.py) · [Prefill samples](prefill-methods.json) · [Prefill validation](../../evaluation/check_methods.py)
