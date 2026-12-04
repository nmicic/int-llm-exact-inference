#!/usr/bin/env python3
"""Reviewer's provenance check: are the fixture's W and X really what the claim says?

Independent of tools/prepare.py:
  * parses the safetensors JSON header itself to locate the tensors by NAME
    (prepare.py uses eight hard-coded byte offsets),
  * converts BF16 -> Q16.48 with its own integer rule  (128+mant) * 2^(e-86),
  * reads the native .mgw image with its own reader (layout from llama_int.c structs),
  * recomputes RMSNorm and the projection in IEEE double and compares with the
    fixed-point fixture values (a semantic check, tolerance reported).

Usage: provenance.py FIXTURE SAFETENSORS [MGW]
"""
import hashlib
import json
import math
import struct
import sys

ROWS, K = 256, 2048
TOKENS = (1, 450, 7483, 310, 3444, 338)      # PROMPT_FRANCE in llama_int.c:3048
PINNED = {"kproj": 331381304, "norm": 262167096, "e1": 131099192, "e450": 132938296,
          "e7483": 161745464, "e310": 132364856, "e3444": 145201720, "e338": 132479544}


def bf16_to_q48(bits):
    sign, exp, mant = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    if exp == 0:
        return 0                       # zero / subnormal (< 2^-126) underflow Q16.48
    if exp == 0xFF:
        raise ValueError("inf/nan in checkpoint slice")
    v = (128 + mant) << (exp - 86) if exp >= 86 else (128 + mant) >> (86 - exp)
    return -v if sign else v


def bf16_to_float(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def main():
    fixture, st_path = sys.argv[1], sys.argv[2]
    mgw_path = sys.argv[3] if len(sys.argv) > 3 else None
    ok = True

    data = open(fixture, "rb").read()
    print("fixture SHA-256", hashlib.sha256(data).hexdigest())
    off = 20
    w = struct.unpack_from(f"<{ROWS*K}q", data, off); off += 8 * ROWS * K
    x = struct.unpack_from(f"<{6*K}q", data, off); off += 8 * 6 * K
    off += 16 * 6 * ROWS
    y = struct.unpack_from(f"<{6*ROWS}q", data, off)

    with open(st_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n

        def tensor(name):
            t = header[name]
            return t["dtype"], t["shape"], base + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0]

        kd, ks, ko, kn = tensor("model.layers.0.self_attn.k_proj.weight")
        nd, ns, no, nn = tensor("model.layers.0.input_layernorm.weight")
        ed, es, eo, en = tensor("model.embed_tokens.weight")
        print(f"k_proj  dtype={kd} shape={ks} abs_offset={ko} bytes={kn}")
        print(f"norm    dtype={nd} shape={ns} abs_offset={no} bytes={nn}")
        print(f"embed   dtype={ed} shape={es} abs_offset={eo} bytes={en}")
        checks = {
            "k_proj is BF16 [256,2048]": (kd, ks) == ("BF16", [ROWS, K]),
            "norm is BF16 [2048]": (nd, ns) == ("BF16", [K]),
            "embed is BF16 [32000,2048]": (ed, es) == ("BF16", [32000, K]),
            "k_proj offset == prepare.py pin": ko == PINNED["kproj"],
            "norm offset == prepare.py pin": no == PINNED["norm"],
        }
        for t in TOKENS:
            checks[f"embed row {t} offset == prepare.py pin"] = eo + 2 * K * t == PINNED[f"e{t}"]

        def read_bf16(offset, count):
            f.seek(offset)
            return struct.unpack(f"<{count}H", f.read(2 * count))

        kraw = read_bf16(ko, ROWS * K)
        nraw = read_bf16(no, K)
        eraw = {t: read_bf16(eo + 2 * K * t, K) for t in TOKENS}

    wq = [bf16_to_q48(b) for b in kraw]
    checks["fixture W == reviewer BF16->Q16.48 of k_proj (524288 values)"] = list(w) == wq
    exps = [(b >> 7) & 0xFF for b in kraw]
    tz = min(((v & -v).bit_length() - 1) for v in wq if v)
    print(f"k_proj BF16 exponent field range {min(exps)}..{max(exps)} (value 2^{min(exps)-127}..2^{max(exps)-127}); "
          f"zeros={sum(v == 0 for v in wq)}; min trailing zero bits in Q16.48 = {tz}")
    smallest = min(range(len(wq)), key=lambda i: abs(wq[i]) if wq[i] else 1 << 70)
    print(f"smallest |w|: index {smallest} (row {smallest // K}, col {smallest % K}) bf16=0x{kraw[smallest]:04x} "
          f"float={bf16_to_float(kraw[smallest]):.6e} q48={wq[smallest]}")
    lowest = [i for i, v in enumerate(wq) if v and ((v & -v).bit_length() - 1) == tz]
    print(f"weights whose lowest set bit is bit {tz}: {len(lowest)}; first: index {lowest[0]} bf16=0x{kraw[lowest[0]]:04x} "
          f"float={bf16_to_float(kraw[lowest[0]]):.6e}")
    checks["no k_proj weight lost bits in conversion (exp field >= 86)"] = min(e for e in exps if e) >= 86

    normq = [bf16_to_q48(b) for b in nraw]
    embq = {t: [bf16_to_q48(b) for b in eraw[t]] for t in TOKENS}

    if mgw_path:
        with open(mgw_path, "rb") as f:
            magic, version, endian, count, index, dataoff = struct.unpack("<4sIIIQQ32x", f.read(64))
            checks["mgw header"] = (magic, version, endian) == (b"MGW\0", 1, 0x01020304)
            f.seek(index)
            entries = {}
            for _ in range(count):
                name, num, toff, ndims, s0, s1, _r = struct.unpack("<64sQQIIII", f.read(96))
                entries[name.split(b"\0", 1)[0].decode()] = (num, toff, ndims, s0, s1)

            def mgw(name, start, cnt):
                num, toff, *_ = entries[name]
                assert start + cnt <= num
                f.seek(toff + 8 * start)
                return list(struct.unpack(f"<{cnt}q", f.read(8 * cnt)))

            print("mgw k_proj entry", entries["model.layers.0.self_attn.k_proj.weight"])
            matched = 0
            checks["mgw k_proj == fixture W"] = mgw("model.layers.0.self_attn.k_proj.weight", 0, ROWS * K) == list(w)
            matched += ROWS * K
            checks["mgw norm == reviewer BF16->Q16.48"] = mgw("model.layers.0.input_layernorm.weight", 0, K) == normq
            matched += K
            for t in TOKENS:
                checks[f"mgw embed row {t} == reviewer BF16->Q16.48"] = mgw("model.embed_tokens.weight", K * t, K) == embq[t]
                matched += K
            print(f"mgw entries compared by the reviewer's reader: {matched}")

    # Semantic check in IEEE double: x ~= rmsnorm(embed)*norm_weight, y ~= W.x
    wf = [bf16_to_float(b) for b in kraw]
    nf = [bf16_to_float(b) for b in nraw]
    worst_x = worst_y = 0.0
    scale_y = 0.0
    for ti, t in enumerate(TOKENS):
        e = [bf16_to_float(b) for b in eraw[t]]
        inv = 1.0 / math.sqrt(math.fsum(v * v for v in e) / K + 1e-5)
        xf = [v * inv * g for v, g in zip(e, nf)]
        xq = [v / 2.0 ** 48 for v in x[ti * K:(ti + 1) * K]]
        worst_x = max(worst_x, max(abs(a - b) for a, b in zip(xf, xq)))
        for r in range(ROWS):
            yf = math.fsum(a * b for a, b in zip(wf[r * K:(r + 1) * K], xf))
            yq = y[ti * ROWS + r] / 2.0 ** 48
            worst_y = max(worst_y, abs(yf - yq))
            scale_y = max(scale_y, abs(yq))
    print(f"float64 cross-check: max |x_float - x_q48| = {worst_x:.3e}; max |y_float - y_q48| = {worst_y:.3e} "
          f"(largest |y| = {scale_y:.4f})")
    checks["fixture X matches float RMSNorm(embedding)*weight within 1e-6"] = worst_x < 1e-6
    checks["fixture Q16.48 output matches float projection within 1e-6"] = worst_y < 1e-6

    for name, val in checks.items():
        print(("ok   " if val else "FAIL ") + name)
        ok &= bool(val)
    print("PROVENANCE PASS" if ok else "PROVENANCE FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
