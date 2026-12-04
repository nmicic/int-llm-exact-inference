"""Build the layer-zero TinyLlama fixture from eight pinned checkpoint byte ranges."""
import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

REV = "5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1"
URL = f"https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/{REV}/model.safetensors"
FIXTURE_SHA256 = "30092917eaf52b952b2e23f6f7a893e6da577bd488cf184cfd973a0b732d45f9"
ROWS, K = 256, 2048
TOKENS = (1, 450, 7483, 310, 3444, 338)
# name, absolute byte offset, number of BF16 elements, SHA-256 of those bytes
SLICES = [
    ("kproj", 331381304, ROWS*K, "daeb9b22d1dc4874914191908929c7827d86cd8228fd03d9a78318c8a91d36fb"),
    ("norm", 262167096, K, "e7595117a037269c89af6a9259b37916693007060f9088b69272a3a1b262c4f5"),
    ("e1", 131099192, K, "9cfe6175d15ce9a9866c7c8eb63a9aaa2f929e93e9111fd7d1f8cbbbf90144ca"),
    ("e450", 132938296, K, "ec7c8a9bebd5aa374c4b9026826c9c30d52ab1db56d1b94da29cd83686ea722f"),
    ("e7483", 161745464, K, "66362212cc9cec5ed6e64c1f3b90e365d2c9f392bc0a5d98d522e33be81a17e0"),
    ("e310", 132364856, K, "60d961a8480c5c5555e4c2d8d3392e9a6634ec4fbf397775c29441ef8338d194"),
    ("e3444", 145201720, K, "ee0e76c1ec9f4afd76a8a7ca3c412d40d49c9546c9087e662fd4d101cc8edb1a"),
    ("e338", 132479544, K, "8a993941052513fb8369c206499312c2447d35212800db46baa3d9d77b24bd71"),
]

def get_slice(cache, checkpoint, name, start, count, digest):
    dest = cache / (name + ".bin")
    size = 2 * count

    def valid(data):
        return len(data) == size and hashlib.sha256(data).hexdigest() == digest

    if dest.exists():
        data = dest.read_bytes()
        if valid(data):
            return data
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if checkpoint:
            with open(checkpoint, "rb") as f:
                f.seek(start)
                data = f.read(size)
            tmp_path.write_bytes(data)
        else:
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "2", "--max-time", "60", "--max-filesize", str(size),
                            "--range", f"{start}-{start+size-1}", "--output", str(tmp_path),
                            f"{URL}?range_id={start}"], check=True)
            data = tmp_path.read_bytes()
        if not valid(data):
            raise ValueError(f"{name}: checkpoint slice length or SHA-256 mismatch")
        os.replace(tmp_path, dest)
        return data
    finally:
        tmp_path.unlink(missing_ok=True)

def verify_native(path, tensors):
    expected = [("model.layers.0.self_attn.k_proj.weight", "kproj", 0),
                ("model.layers.0.input_layernorm.weight", "norm", 0)]
    expected.extend(("model.embed_tokens.weight", f"e{t}", K*t) for t in TOKENS)
    matched = 0
    with open(path, "rb") as f:
        header = struct.unpack("<4sIIIQQ32x", f.read(64))
        magic, version, endian, count, index, data = header
        if (magic, version, endian) != (b"MGW\0", 1, 0x01020304) or index + count*96 > data:
            raise ValueError("expected a little-endian v1 MGW index")
        entries = {}
        f.seek(index)
        for _ in range(count):
            name, size, offset = struct.unpack("<64sQQ16x", f.read(96))
            entries[name.split(b"\0", 1)[0].decode("ascii")] = (size, offset)
        for name, key, start in expected:
            tensor = tensors[key]
            size, offset = entries[name]
            if start + len(tensor) > size:
                raise ValueError(f"{name}: native tensor too short")
            f.seek(offset + 8*start)
            if f.read(8*len(tensor)) != bytes(tensor):
                raise ValueError(f"{name}: native Q16.48 weights disagree at slice {key}")
            matched += len(tensor)
    print(f"Native MGW check: {matched} Q16.48 weights and embedding/norm values matched")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, default=Path("build/oracle.so"))
    parser.add_argument("--output", type=Path, default=Path("build/kproj.bin"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/tinyllama"))
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT"))
    parser.add_argument("--mgw", default=os.environ.get("MGW"), help="also cross-check these slices in a native Q16.48 model")
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("this fixed-width binary fixture requires a little-endian producer")
    args.cache.mkdir(parents=True, exist_ok=True)
    lib = ct.CDLL(str(args.oracle.resolve()))
    fixed, bf = ct.c_int64, ct.c_uint16
    p, integer = ct.POINTER(fixed), ct.c_int
    lib.convert_bf16.argtypes = [ct.POINTER(bf), p, integer]
    lib.normalize_embedding.argtypes = [p, p, p, integer]
    lib.project.argtypes = [p, p, p, integer, integer]
    lib.project.restype = lib.normalize_embedding.restype = lib.convert_bf16.restype = None

    tensors = {}
    for name, start, count, digest in SLICES:
        data = get_slice(args.cache, args.checkpoint, name, start, count, digest)
        tensor = (fixed * count)()
        lib.convert_bf16((bf * count).from_buffer_copy(data), tensor, count)
        tensors[name] = tensor
    if args.mgw:
        verify_native(args.mgw, tensors)
    w = tensors["kproj"]
    weights = list(w)
    inputs, shifted, full = bytearray(), bytearray(), bytearray()
    for token in TOKENS:
        x, y = (fixed * K)(), (fixed * ROWS)()
        lib.normalize_embedding(x, tensors[f"e{token}"], tensors["norm"], K)
        lib.project(y, w, x, ROWS, K)
        inputs.extend(bytes(x))
        shifted.extend(bytes(y))
        values = list(x)
        for row in range(ROWS):
            start = row * K
            dot = sum(a*b for a, b in zip(weights[start:start+K], values))
            if dot >> 48 != y[row]:
                raise ValueError(f"unshifted Python dot disagrees with C oracle at token {token}, row {row}")
            full.extend(dot.to_bytes(16, "little", signed=True))
    header = struct.pack("<8sIII", b"Q48CRT01", ROWS, K, len(TOKENS))
    fixture = b"".join((header, bytes(w), inputs, full, shifted))
    digest = hashlib.sha256(fixture).hexdigest()
    if digest != FIXTURE_SHA256:
        raise ValueError(f"fixture SHA-256 {digest} disagrees with pinned int-llm oracle")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_bytes(fixture)
        os.replace(path, args.output)
    finally:
        path.unlink(missing_ok=True)
    print(f"{args.output}  {len(fixture)} bytes  SHA-256 {digest}")

if __name__ == "__main__":
    main()
