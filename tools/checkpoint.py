"""Fetch the pinned BF16 source, rebuild the integer checkpoint, or stage a Hub bundle."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REV = "5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1"
FILES = {
    "config.json": "5dd5b9c7cbfa6efafb1bada1c865835cd8eb1c4130e2de20b9ca062d45b74544",
    "tokenizer.json": "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
    "model.safetensors": "6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933",
}
PACKED = "fa733f5afdec220a91fbaae17ce00bcc20685f25afadd3eec92cfde0af1192c7"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path.name}: unexpected SHA-256")


def make_model_directory(directory):
    """Create missing path components with write access only for their owner."""
    missing = []
    while not directory.exists():
        missing.append(directory)
        directory = directory.parent
    for path in reversed(missing):
        path.mkdir(mode=0o755, exist_ok=True)


def fetch(directory):
    make_model_directory(directory.absolute())
    for name, expected in FILES.items():
        dest = directory / name
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                part = Path(tmp) / name
                subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", part,
                                f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"], check=True)
                verify(part, expected)
                # Fails safely if another process published a file while this fetch was running.
                try:
                    os.link(part, dest)
                except FileExistsError:
                    verify(dest, expected)
        else:
            verify(dest, expected)
        print(name, expected, flush=True)


def pack(model, output):
    folder = output.absolute().parent
    make_model_directory(folder)
    if folder.stat().st_mode & 0o022:
        sys.exit(f"{folder} allows group or world writes. Choose a directory for your own outputs, "
                 f"or, if this one is yours alone, run chmod go-w {shlex.quote(str(folder))}")
    subprocess.run([sys.executable, ROOT / "vendor/precision-ladder/tools/safetensors_to_mgwi.py",
        "--default-bits", "11", "--set", "model.layers.*.self_attn.*_proj.weight=12",
        "--set", "model.layers.*.mlp.*_proj.weight=12",
        "--expect-source-sha256", FILES["model.safetensors"], "--expect-config-sha256", FILES["config.json"],
        "--expect-output-sha256", PACKED, model, output], check=True)


def stage(checkpoint, dest, code_url):
    from urllib.parse import urlparse
    url = urlparse(code_url)
    parts = url.path.strip("/").split("/", 3)
    if (url.scheme != "https" or url.netloc != "github.com" or url.params or url.query or url.fragment
            or len(parts) < 2 or not all(parts)
            or (len(parts) != 2 and (len(parts) != 4 or parts[2] != "tree"))):
        raise ValueError("supply an HTTPS GitHub repository URL or a tagged tree URL")
    revision = parts[3] if len(parts) == 4 else "HEAD"
    file_url = f"https://github.com/{parts[0]}/{parts[1]}/blob/{revision}"
    if dest.exists():
        raise FileExistsError("choose a new staging directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        target = bundle / "tinyllama.mgwi"
        shutil.copyfile(checkpoint, target)
        verify(target, PACKED)
        card = (ROOT / "publication/huggingface/README.md").read_text()
        card = card.replace("{{CODE_URL}}", code_url.rstrip("/")).replace("{{CODE_FILE_URL}}", file_url)
        (bundle / "README.md").write_text(card)
        shutil.copyfile(ROOT / "LICENSE", bundle / "LICENSE")
        (bundle / ".gitattributes").write_text("*.mgwi filter=lfs diff=lfs merge=lfs -text\n")
        (bundle / "SHA256SUMS").write_text(f"{PACKED}  tinyllama.mgwi\n")
        bundle.rename(dest)
    print(f"Staged {dest} ({target.name}, verified SHA-256 {PACKED})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch").add_argument("model", type=Path)
    p = sub.add_parser("pack")
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("stage")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--code-url", required=True)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.model)
    elif args.action == "pack":
        pack(args.model, args.output)
    else:
        stage(args.checkpoint, args.destination, args.code_url)


if __name__ == "__main__":
    main()
