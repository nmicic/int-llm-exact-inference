#!/usr/bin/env python3
"""Independent reviewer's checker for the int-llm-crt K-projection fixture.

Everything here uses Python arbitrary-precision integers and the textbook CRT
formula  S = sum_i a_i * (P/m_i) * ((P/m_i)^-1 mod m_i)  (mod P).  Nothing is
imported from the spike; only the fixture byte layout is taken from
tools/prepare.py (header "<8sIII", W int64, X int64, full sums int128, Q16.48
int64, all little-endian).

Usage:  crt_check.py FIXTURE [--json OUT.json] [--selftest]
Exit status 0 only if every check passes.
"""
import argparse
import hashlib
import json
import math
import random
import struct
import sys
import time
from operator import mul

INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
INT32_MAX = (1 << 31) - 1
Q = 48  # final arithmetic right shift


def ctz(n):
    return (n & -n).bit_length() - 1


def load(path):
    data = open(path, "rb").read()
    magic, rows, k, tokens = struct.unpack_from("<8sIII", data, 0)
    nw, nx, ny = rows * k, tokens * k, tokens * rows
    expect = 20 + 8 * nw + 8 * nx + 16 * ny + 8 * ny
    if magic != b"Q48CRT01" or len(data) != expect:
        raise SystemExit(f"unexpected fixture: magic={magic!r} size={len(data)} expected={expect}")
    off = 20
    w = struct.unpack_from(f"<{nw}q", data, off); off += 8 * nw
    x = struct.unpack_from(f"<{nx}q", data, off); off += 8 * nx
    full = [int.from_bytes(data[off + 16 * i: off + 16 * i + 16], "little", signed=True) for i in range(ny)]
    off += 16 * ny
    shifted = struct.unpack_from(f"<{ny}q", data, off)
    return {
        "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
        "rows": rows, "k": k, "tokens": tokens,
        "w": [w[r * k:(r + 1) * k] for r in range(rows)],
        "x": [x[t * k:(t + 1) * k] for t in range(tokens)],
        "full": full, "shifted": list(shifted),
    }


# ---------------------------------------------------------------- range proof
def greedy_moduli(window):
    """Largest-first pairwise-coprime moduli <= 256 whose product strictly exceeds window."""
    mods, product = [], 1
    for m in range(256, 1, -1):
        if math.gcd(product, m) != 1:
            continue
        mods.append(m)
        product *= m
        if product > window:
            return mods, product
    raise SystemExit("ran out of INT8 moduli")


def pairwise_coprime(mods):
    return all(math.gcd(a, b) == 1 for i, a in enumerate(mods) for b in mods[i + 1:])


def bounds(fx, xmax=None):
    """Return the three signed windows of the README table (and the data behind them)."""
    k = fx["k"]
    allw = [v for row in fx["w"] for v in row]
    nonzero = [v for v in allw if v]
    common = min(ctz(v) for v in nonzero)                 # exact common power of two
    assert all(v % (1 << common) == 0 for v in allw)
    assert any((v >> common) & 1 for v in nonzero)        # and it is maximal
    wmax = max(abs(v) for v in allw)
    if xmax is None:
        xmax = max(abs(v) for row in fx["x"] for v in row)
    row_l1 = [sum(abs(v) >> common for v in row) for row in fx["w"]]
    worst_row = max(range(len(row_l1)), key=row_l1.__getitem__)
    return {
        "common_low_zero_bits": common, "zero_weights": len(allw) - len(nonzero),
        "wmax": wmax, "xmax": xmax, "max_row_l1_shifted": row_l1[worst_row], "worst_row": worst_row,
        # |sum_j w_j x_j| <= B  for every row; window = 2B must be < product
        "B_entry": k * wmax * xmax,
        "B_entry_shifted": k * (wmax >> common) * xmax,
        "B_row_l1_shifted": row_l1[worst_row] * xmax,
    }


# ---------------------------------------------------------------- arithmetic
def balanced(v, m):
    """Signed INT8 representative of v mod m (what an INT8 GEMM would be fed)."""
    r = v % m
    return r - m if r >= (m + 1) // 2 else r


def direct_sums(w, x):
    return [[sum(map(mul, wr, xt)) for wr in w] for xt in x]


def textbook_crt(mods):
    product = math.prod(mods)
    coef = [(product // m) * pow(product // m, -1, m) for m in mods]
    for m, c in zip(mods, coef):
        assert c % m == 1 and all(c % o == 0 for o in mods if o != m)

    def lift(residues):
        v = sum(c * (r % m) for c, r, m in zip(coef, residues, mods)) % product
        return v - product if 2 * v >= product else v       # representative in [-P/2, P/2)
    return product, lift


def crt_sums(w, x, shift, mods):
    """Per-modulus INT8 dot products -> textbook CRT -> signed lift -> restore the 2^shift factor.
    Returns (sums, max |channel dot|, int8 range seen)."""
    product, lift = textbook_crt(mods)
    wres = [[tuple(balanced(v >> shift, m) for v in row) for row in w] for m in mods]
    xres = [[tuple(balanced(v, m) for v in row) for row in x] for m in mods]
    lo = min(min(min(r) for r in plane) for plane in wres + xres)
    hi = max(max(max(r) for r in plane) for plane in wres + xres)
    assert -128 <= lo and hi <= 127, "residue does not fit INT8"
    peak, out = 0, []
    for t in range(len(x)):
        row_out = []
        for r in range(len(w)):
            dots = [sum(map(mul, wres[c][r], xres[c][t])) for c in range(len(mods))]
            peak = max(peak, max(abs(d) for d in dots))
            row_out.append(lift(dots) << shift)
        out.append(row_out)
    return out, peak, (lo, hi)


def first_mismatch(label, got, want, tokens, rows):
    for t in range(tokens):
        for r in range(rows):
            a, b = got(t, r), want(t, r)
            if a != b:
                return {"check": label, "token_index": t, "row": r, "got": a, "want": b}
    return None


def wrap64(v):
    """(int64_t)(v) as the upstream cast does after the arithmetic shift."""
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >> 63 else v


def verify(fx, log):
    """Run every numerical check; return (summary dict, list of mismatches)."""
    rows, k, tokens = fx["rows"], fx["k"], fx["tokens"]
    w, x = fx["w"], fx["x"]
    bad = []
    S = direct_sums(w, x)

    def note(m):
        if m:
            bad.append(m)

    note(first_mismatch("python direct sum vs fixture full 128-bit sum",
                        lambda t, r: S[t][r], lambda t, r: fx["full"][t * rows + r], tokens, rows))
    note(first_mismatch("python direct sum >> 48 vs fixture Q16.48",
                        lambda t, r: wrap64(S[t][r] >> Q), lambda t, r: fx["shifted"][t * rows + r], tokens, rows))

    b = bounds(fx)
    g = b["common_low_zero_bits"]
    plans = {}
    for name, bound, shift in (("entry maxima", b["B_entry"], 0),
                               ("factored entry maxima", b["B_entry_shifted"], g),
                               ("factored row L1", b["B_row_l1_shifted"], g)):
        window = 2 * bound
        mods, product = greedy_moduli(window)
        t0 = time.time()
        C, peak, rng = crt_sums(w, x, shift, mods)
        worst = max(abs(S[t][r]) >> shift for t in range(tokens) for r in range(rows))
        note(first_mismatch(f"[{name}] textbook CRT sum vs python direct sum",
                            lambda t, r: C[t][r], lambda t, r: S[t][r], tokens, rows))
        note(first_mismatch(f"[{name}] textbook CRT sum vs fixture full 128-bit sum",
                            lambda t, r: C[t][r], lambda t, r: fx["full"][t * rows + r], tokens, rows))
        note(first_mismatch(f"[{name}] textbook CRT sum >> 48 vs fixture Q16.48",
                            lambda t, r: wrap64(C[t][r] >> Q), lambda t, r: fx["shifted"][t * rows + r], tokens, rows))
        ok = {
            "pairwise_coprime": pairwise_coprime(mods),
            "strict_uniqueness_product_gt_window": product > window,
            "all_true_sums_within_bound": worst <= bound,
            "int32_channel_worst_case_ok": k * 128 * 128 <= INT32_MAX,
            "int32_channel_observed_ok": peak <= INT32_MAX,
            "product_fits_128_bits": product < (1 << 128),
        }
        for key, val in ok.items():
            if not val:
                bad.append({"check": f"[{name}] {key}"})
        plans[name] = {
            "shift": shift, "moduli": mods, "passes": len(mods),
            "bound_B": bound, "signed_window": window, "signed_window_bits": window.bit_length(),
            "product": product, "product_bits": product.bit_length(),
            "product_over_window": product / window,
            "max_abs_true_sum_shifted": worst, "max_abs_true_sum_bits": worst.bit_length(),
            "bound_over_max_true_sum": bound / worst,
            "max_abs_channel_dot": peak, "int8_range": rng, **ok,
        }
        log(f"  {name:<22} shift={shift:<2} window_bits={window.bit_length():<3} product_bits={product.bit_length():<3} "
            f"passes={len(mods):<2} CRT==direct==fixture: {tokens * rows}/{tokens * rows}  "
            f"max|channel dot|={peak}  ({time.time() - t0:.1f}s)")

    flat = [S[t][r] for t in range(tokens) for r in range(rows)]
    gross = [sum(abs(a * c) for a, c in zip(w[r], x[t])) for t in range(tokens) for r in range(rows)]
    cancel = min(range(len(flat)), key=lambda i: abs(flat[i]) / gross[i])
    summary = {
        "fixture_sha256": fx["sha256"], "fixture_bytes": fx["bytes"],
        "rows": rows, "k": k, "tokens": tokens, "outputs": tokens * rows,
        "bounds": b, "plans": plans,
        "negative_sums": sum(v < 0 for v in flat), "positive_sums": sum(v > 0 for v in flat),
        "zero_sums": sum(v == 0 for v in flat),
        "negative_sums_not_multiple_of_2^48": sum(v < 0 and v % (1 << Q) != 0 for v in flat),
        "max_abs_sum_bits": max(abs(v) for v in flat).bit_length(),
        "min_abs_sum": min(abs(v) for v in flat),
        "strongest_cancellation": {"token_index": cancel // rows, "row": cancel % rows,
                                   "sum": flat[cancel], "sum_of_abs_terms": gross[cancel],
                                   "ratio": abs(flat[cancel]) / gross[cancel]},
        "floor_vs_truncate_differs": sum((v >> Q) != int(v / (1 << Q)) if False else (v >> Q) != -((-v) >> Q) for v in flat if v < 0),
    }
    return summary, bad


# ------------------------------------------------- any-int64 (14-pass) claim
def any_int64(fx, log):
    rows, k = fx["rows"], fx["k"]
    w = fx["w"]
    b = bounds(fx, xmax=1 << 63)            # |INT64_MIN| = 2^63 is the largest magnitude
    g, bound = b["common_low_zero_bits"], b["B_row_l1_shifted"]
    window = 2 * bound
    mods, product = greedy_moduli(window)
    one_fewer = math.prod(mods[:-1])
    star = b["worst_row"]
    rnd = random.Random(20261203)
    probes = {
        "author A: alternate INT64_MAX/INT64_MIN": [INT64_MIN if j % 2 else INT64_MAX for j in range(k)],
        "author B: signs of row 0": [INT64_MIN if w[0][j] < 0 else INT64_MAX for j in range(k)],
        f"reviewer C+: aligned with max-L1 row {star}": [INT64_MIN if w[star][j] < 0 else INT64_MAX for j in range(k)],
        f"reviewer C-: anti-aligned with max-L1 row {star}": [INT64_MIN if w[star][j] > 0 else INT64_MAX for j in range(k)],
        "reviewer D: all INT64_MIN": [INT64_MIN] * k,
        "reviewer E: all INT64_MAX": [INT64_MAX] * k,
        "reviewer F: uniform random int64": [rnd.randint(INT64_MIN, INT64_MAX) for _ in range(k)],
        "reviewer G: random extremes": [rnd.choice((INT64_MIN, INT64_MAX, -1, 0, 1)) for _ in range(k)],
    }
    x = list(probes.values())
    S = direct_sums(w, x)
    C, peak, rng = crt_sums(w, x, g, mods)
    bad, per_probe = [], {}
    for p, name in enumerate(probes):
        m = first_mismatch(f"[any-int64] {name}: textbook CRT vs direct",
                           lambda t, r: C[t][r], lambda t, r: S[t][r], p + 1, rows)
        worst = max(abs(v) >> g for v in S[p])
        per_probe[name] = {"max_abs_sum_shifted_bits": worst.bit_length(), "fraction_of_bound": worst / bound,
                           "rows_matching": sum(C[p][r] == S[p][r] for r in range(rows))}
        if worst > bound:
            bad.append({"check": f"[any-int64] {name}: sum exceeds bound"})
    m = first_mismatch("[any-int64] textbook CRT vs direct", lambda t, r: C[t][r], lambda t, r: S[t][r], len(x), rows)
    if m:
        bad.append(m)
    # a 13-modulus product must genuinely be too small for the claimed worst case, otherwise 14 is not "needed"
    info = {
        "shift": g, "moduli": mods, "passes": len(mods), "bound_B": bound,
        "signed_window_bits": window.bit_length(), "product_bits": product.bit_length(),
        "strict_uniqueness_product_gt_window": product > window, "pairwise_coprime": pairwise_coprime(mods),
        "product_over_window": product / window,
        "previous_product_bits": one_fewer.bit_length(), "previous_product_gt_window": one_fewer > window,
        "max_abs_full_sum_bits_bound": (bound << g).bit_length(), "full_sum_fits_signed_128": (bound << g) < (1 << 127),
        "max_abs_channel_dot": peak, "int8_range": rng, "probes": per_probe,
    }
    for key in ("strict_uniqueness_product_gt_window", "pairwise_coprime", "full_sum_fits_signed_128"):
        if not info[key]:
            bad.append({"check": f"[any-int64] {key}"})
    log(f"  any signed int64 input   shift={g} window_bits={window.bit_length()} product_bits={product.bit_length()} "
        f"passes={len(mods)}  probes: {len(x)} x {rows} rows, CRT==direct: "
        f"{sum(v['rows_matching'] for v in per_probe.values())}/{len(x) * rows}")
    for name, v in per_probe.items():
        log(f"      {name:<48} max|S'| = {v['fraction_of_bound']:.6f} of bound, {v['rows_matching']}/{rows}")
    return info, bad


# --------------------------------------------------------------- self test
def selftest(fx):
    """Mutation test: the checker must flag a single corrupted value and locate it."""
    import copy
    rows = fx["rows"]
    quiet = lambda *_: None
    results = []

    def run(label, mutate, expect_token, expect_row):
        f = copy.deepcopy(fx)
        f["w"] = [list(r) for r in f["w"]]
        f["x"] = [list(r) for r in f["x"]]
        mutate(f)
        f["w"] = [tuple(r) for r in f["w"]]
        f["x"] = [tuple(r) for r in f["x"]]
        _, bad = verify(f, quiet)
        hit = [m for m in bad if m.get("token_index") == expect_token and m.get("row") == expect_row]
        results.append((label, bool(bad), bool(hit)))

    run("fixture full sum off by one (token 3,row 77)", lambda f: f["full"].__setitem__(3 * rows + 77, f["full"][3 * rows + 77] + 1), 3, 77)
    run("fixture Q16.48 off by one (token 5,row 255)", lambda f: f["shifted"].__setitem__(5 * rows + 255, f["shifted"][5 * rows + 255] - 1), 5, 255)
    run("weight changed by 2^14 (row 9)", lambda f: f["w"][9].__setitem__(1000, f["w"][9][1000] + (1 << 14)), 0, 9)
    run("activation changed by 1 (token 2)", lambda f: f["x"][2].__setitem__(17, f["x"][2][17] + 1), 2, 0)
    # a window that is too small must produce a wrong reconstruction
    b = bounds(fx)
    mods, _ = greedy_moduli(2 * b["B_row_l1_shifted"])
    S = direct_sums(fx["w"], fx["x"])
    C, _, _ = crt_sums(fx["w"], fx["x"], b["common_low_zero_bits"], mods[:8])
    wrong = sum(C[t][r] != S[t][r] for t in range(fx["tokens"]) for r in range(rows))
    results.append((f"8 moduli (too few) gives wrong sums: {wrong}/{fx['tokens'] * rows}", wrong > 0, wrong > 0))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixture")
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)
    fx = load(args.fixture)
    log(f"fixture {args.fixture}: {fx['bytes']} bytes, SHA-256 {fx['sha256']}")
    log(f"rows={fx['rows']} K={fx['k']} tokens={fx['tokens']}  python {sys.version.split()[0]}")
    log("six-token certificates:")
    summary, bad = verify(fx, log)
    b = summary["bounds"]
    log(f"  common low zero bits of weights = {b['common_low_zero_bits']} (zero weights: {b['zero_weights']}); "
        f"max|w| bits={b['wmax'].bit_length()} max|x| bits={b['xmax'].bit_length()} "
        f"max row L1(|w|>>shift) bits={b['max_row_l1_shifted'].bit_length()} at row {b['worst_row']}")
    log(f"  direct sums: {summary['negative_sums']} negative, {summary['positive_sums']} positive, {summary['zero_sums']} zero; "
        f"largest |sum| has {summary['max_abs_sum_bits']} bits; smallest |sum| = {summary['min_abs_sum']}")
    c = summary["strongest_cancellation"]
    log(f"  strongest cancellation: token index {c['token_index']} row {c['row']}: |sum|/sum|terms| = {c['ratio']:.3e}")
    log(f"  negative sums where floor(>>48) differs from truncation toward zero: {summary['floor_vs_truncate_differs']}")
    log("all-int64 certificate:")
    wide, bad2 = any_int64(fx, log)
    summary["any_int64"] = wide
    bad += bad2
    if args.selftest:
        log("checker self-test (each mutation must be detected and located):")
        for label, detected, located in selftest(fx):
            log(f"  {'ok  ' if detected and located else 'FAIL'} {label}")
            if not (detected and located):
                bad.append({"check": "selftest: " + label})
    summary["mismatches"] = bad
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=1, default=str)
    if bad:
        log("MISMATCHES:")
        for m in bad:
            log("  " + json.dumps(m, default=str))
        sys.exit(1)
    log(f"PASS: {summary['outputs']}/{summary['outputs']} full signed sums and Q16.48 values agree "
        "(fixture == python direct == textbook CRT) for all three certificates.")


if __name__ == "__main__":
    main()
