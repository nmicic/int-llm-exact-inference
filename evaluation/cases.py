"""Generate fixed WikiText-2 test continuations and synthetic token-ID probes."""
import argparse
import hashlib
import json
from pathlib import Path
import random

WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKI_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TOKENIZER_SHA = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"
SEED = 260937693


def main():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path, digest in [(args.parquet, WIKI_SHA), (args.tokenizer, TOKENIZER_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected SHA-256 for {path.name}")
    tok = Tokenizer.from_file(str(args.tokenizer))
    texts = pq.read_table(args.parquet, columns=["text"]).column("text").to_pylist()
    order = list(range(len(texts)))
    rng = random.Random(SEED)
    rng.shuffle(order)
    cases = []
    for row in order:
        index = len(cases)
        length = (8, 16, 24, 32, 48, 64, 80, 96)[index % 8]
        ids = tok.encode(texts[row].strip(), add_special_tokens=False).ids
        if len(ids) < length + 24:
            continue
        start = rng.randrange(len(ids) - length - 24 + 1)
        cases.append(dict(id=f"wiki-{index:02}", row=row, offset=start,
            prompt=ids[start:start + length], targets=ids[start + length:start + length + 24]))
        if len(cases) == 32:
            break
    if len(cases) != 32:
        raise RuntimeError("insufficient test rows")
    lengths = [1, 2, 3, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18, 23, 24, 25,
               30, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 127, 128, 255, 256]
    for index, length in enumerate(lengths):
        prompt = [rng.randrange(32000) for _ in range(length)]
        if index % 8 == 0:
            prompt[0] = (0, 1, 2, 31999)[index // 8]
        cases.append(dict(id=f"ids-{index:02}", prompt=prompt, steps=1 + index % 4))
    args.output.write_text(json.dumps(cases, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
