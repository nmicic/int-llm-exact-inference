"""Instantiate the pinned forward functions a second time with a parallel matvec."""
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
functions = []
for signature in ["static void transformer_layer_forward(", "static fixed_t *llama_forward("]:
    # The pinned C file closes both top-level definitions at column zero.
    matches = re.findall("^" + re.escape(signature) + r".*?^\}", source, re.MULTILINE | re.DOTALL)
    if len(matches) != 1:
        raise ValueError(f"could not locate unique definition of {signature}")
    functions.extend(matches)
Path(sys.argv[2]).write_text("\n\n".join(functions) + "\n")
