"""Use the same fixed-point primitives in CUDA as the serial C reference."""
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
# Qualify file-scope functions and state. CUDA provides its own count-leading-zeros intrinsic.
source = re.sub(r"^static ", "static __device__ ", source, flags=re.MULTILINE)
Path(sys.argv[2]).write_text(source.replace("__builtin_clzll", "__clzll"))
