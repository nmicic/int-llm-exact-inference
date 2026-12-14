# From Euler’s identity to exact dot products with INT8 and CRT

By Nenad Mićić, Belgium · [ORCID](https://orcid.org/0009-0005-6816-8621) · [https://github.com/nmicic/int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) · [DOI (all versions)](https://doi.org/10.5281/zenodo.25017343)

A dot product gives me **480,000**. I can recover that answer from just three remainders, **0, 90 and 59**, even though every number I feed to the multipliers fits in a signed byte. How do I know which of the millions of possible integers those three remainders describe?

[Try the interactive example](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0). Add one channel at a time. The first leaves 8,209 candidates, the second leaves 32, and the third leaves one. The gold line marks the answer from direct multiplication.

![The candidate counts narrow from 2,101,401 to 8,209, then 32, then the single dot product 480,000.](int8-crt.png)

My route to this calculation began with two visual experiments. In the first, I checked what remained of Euler’s identity when I computed sine and cosine with integers. In the second, I followed patterns of prime numbers in Cunningham chains. I later reused the same Chinese remainder theorem (CRT) calculation from my prime search to recover exact integer dot products on a GPU.

The method worked. In my TinyLlama tests on an RTX 5090, another exact method, splitting integers into bytes, was faster in **10 of 12** comparisons of prompt processing. [6] Both methods have to match the same integer reference, so I can change the implementation and check every output score.

## Euler’s identity with fixed-point arithmetic

The [int-llm math gallery](https://nmicic.github.io/int-llm/viz/) builds up to [Euler’s identity](https://nmicic.github.io/int-llm/viz/math/euler-complete-journey.html)

$$
e^{i\pi}+1=0.
$$

A complex number has two components. I can store each as an integer if I define a scale and a rule for rounding after each operation.

In `fp_math.h`, a Q16.48 value is a signed integer whose interpretation uses a scale of 2⁴⁸. The Euler path initializes an integer approximation to π, prepares CORDIC constants through integer calculations, and evaluates sine and cosine with a shift-and-add rotation loop. Initialization also uses integer multiplication, division, and square root. [10]

The integer scale gives a representation grid. Each function still has its own approximation error, input domain, and rounding behavior.

### A reproducible integer result

The current Euler test uses

$$
e^{i\theta}=\cos\theta+i\sin\theta
$$

and calls `fp_sincos(FP_PI, ...)` to compute the two components. [11] I ran the C probe in the appendix with both the native wide-integer backend and the portable two-word backend. Both produced these stored values.

| Quantity | Stored integer |
|---|---:|
| One | 281,474,976,710,656 |
| Computed π | 884,279,719,003,552 |
| Cosine at the computed π | −281,474,976,710,667 |
| Sine at the computed π | 0 |
| Real component after adding one | −11 |
| Cosine at zero angle | 281,474,976,710,667 |
| Sine at zero angle | 0 |

The observed residual is therefore

$$
(-11\cdot2^{-48},\,0)\approx(-3.908\times10^{-14},\,0).
$$

Why exactly −11? The function folds angles beyond a quarter turn back into the range where its rotation converges. At the stored value of π, the subtraction π − π gives exactly zero and the cosine changes sign. The cosine at zero comes out eleven units above one, which accounts for the entire residual. [10]

The two backends agree on a useful regression test. The cancellation also tells us what that test can establish. Checking the accuracy of π requires a separate comparison, and checking the rotation at other angles requires other inputs.

The Euler animation uses JavaScript `Number`, `Math.PI` and `Math.atan` to illustrate the geometry. The C probe gives the integer results in the table. [12] The CRT visualization later in this article uses JavaScript `BigInt` for the calculation itself.

## Why Cunningham chains line up

I first noticed this pattern in two views of my [Cunningham chain search](https://nmicic.github.io/cunningham-chain-search/visualizations/). Switch between [p+1 Analysis](https://nmicic.github.io/cunningham-chain-search/visualizations/p1-analysis/) and [3D Fold](https://nmicic.github.io/cunningham-chain-search/visualizations/3d-fold/) and follow the primes 89, 179 and 359.

For a first-kind chain,

$$
p_{j+1}=2p_j+1.
$$

Shift the label by one and the relationship becomes

$$
p_{j+1}+1=2(p_j+1).
$$

That is an exact doubling relation. The odd part of *p* + 1 stays unchanged along the chain, and so do the flags showing which odd primes divide it.

### From doubling to a position on the grid

Both tools double an integer until it reaches the bottom layer, which starts at *D*². They subtract *D*² to get an index. The remainder and quotient give the horizontal coordinates

$$
X=\text{index}\bmod D,\qquad
Z=\lfloor\text{index}/D\rfloor.
$$

The 3D view retains the height. The p+1 view keeps the topmost number in each column. This is the precise sense in which the p+1 grid is a top projection of the 3D fold. [13][14]

Set *D* to 16. The three primes and their shifted values land at the following positions.

| Prime p | p + 1 | Position of p: (X, Z) | Position of p + 1: (X, Z) |
|---:|---:|---|---|
| 89 | 90 | (4, 6) | (8, 6) |
| 179 | 180 | (6, 6) | (8, 6) |
| 359 | 360 | (7, 6) | (8, 6) |

The primes occupy a horizontal segment. Their shifted values 90, 180 and 360 all reach the same bottom representative, 360. Subtract 256 and the index is 104. Dividing by 16 gives quotient 6 and remainder 8. That explains the shared column (8, 6).

### Where the remainders enter

For each highlighted small prime *q*, a lit p+1 factor cell says

$$
q\mid p+1\quad\Longleftrightarrow\quad p\equiv-1\pmod q.
$$

The flags for 3 and 5 stay lit because both primes divide 90, 180 and 360. CRT combines those conditions into one

$$
p\equiv14\pmod{15}.
$$

A lit flag gives one residue condition. An unlit flag excludes one possibility and leaves the rest open. The grid positions come from doubling, while the factor flags show what persists modulo each prime. [13]

My CPU sieve uses `crt_combine` to merge allowed remainders one prime at a time into possible chain starts. I reused the same recurrence for a TinyLlama projection. The inputs to the merge are now the remainders of a dot product. The moduli stay fixed for a matrix, so I compute their prefix products and inverses once and reuse them for every row and token. [1][15][18]

## Using small multipliers for a wide result

Suppose the weights and activations are already integers. Their dot product can require far more than eight bits. For each of several moduli, replace each operand by a small signed integer with the same remainder. Multiply and add those small numbers. If the combined range is large enough, CRT recovers the original dot product exactly.

Ootomo, Ozaki and Yokota split operands into slices and used integer Tensor Cores to emulate double-precision matrix multiplication. [19] Ozaki Scheme II uses residues and CRT. Mazumder, Calotoiu and Hoefler studied how to choose the low-precision products. [20][21] Here I measure a fixed-point transformer against an integer reference. [15]

## From TinyLlama weights to INT8 inputs

In the CRT path, an INT8 multiplier sees **one residue of a weight**. To understand what that value means, start with the checkpoint that defines the integer calculation.

### Choosing the integer checkpoint

I started from TinyLlama’s original BF16 weights in a SafeTensors file. BF16 is a 16-bit floating-point format. These experiments use two integer checkpoint formats. [Original TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · [Two-byte TinyLlama MGWI](https://huggingface.co/nmicic/TinyLlama-1.1B-Chat-v1.0-MGWI)

| Integer checkpoint | Weight values used by its reference |
|---|---|
| Original wide MGW | Signed 64-bit codes on a Q16.48 grid. |
| Two-byte MGWI | Signed 16-bit codes. Attention and feed-forward projections use F12. Embeddings, normalization weights and the vocabulary head use F11. |

F12 means twelve fractional bits. Divide a stored code by 2¹² to read its value. F11 uses eleven fractional bits.

The converter follows **BF16 bits → Q16.48 codes → rounded F11/F12 codes**. Very small values can lose bits at the first step. The second rounds to the nearest grid value, with ties away from zero, and rejects codes outside the signed 16-bit range. [16]

The conversion defines the integer weights. CRT then has to recover their dot products exactly. The same arithmetic would work with codes produced directly by an integer trainer. [5][6][15]

### How the GPU executes a projection

| Step | Representation | What happens |
|---|---|---|
| Load | 16-bit or 64-bit codes | Read each tensor’s scale. |
| Plan | Bounds on the dot product | Check the accumulator width and select enough coprime moduli. |
| Encode | One INT8 plane per modulus for each operand | Choose signed representatives with the same remainder. |
| Multiply | INT8 inputs and INT32 channel sums | Run a matrix product for each modulus. |
| Reconstruct | Wider integers | Combine the remainders and recover the signed dot product. |
| Scale | The model’s activation format | Apply the specified shift and any saturation. |

The planner chooses the number of residue planes from the range of the projection. The three channels below are enough for a small teaching example. [1–4]

### Follow one source weight end to end

I chose **0.25** because it is exactly representable in BF16 and on both integer grids. Its BF16 bit pattern is `0x3e80`.

| Stage | Value or code |
|---|---|
| Source BF16 value | 0.25 |
| Q16.48 code | 0.25 × 2⁴⁸ = 70368744177664 |
| F12 code for an attention or MLP projection | 0.25 × 2¹² = 1024 |

To see what the multipliers receive, take the unshifted F12 code **1024**. Its first three centered residues are easy to calculate.

| Channel | INT8 value | Exact relationship |
|---|---:|---|
| Modulo 256 | 0 | 1024 = 4 × 256 |
| Modulo 255 | 4 | 1024 = 4 × 255 + 4 |
| Modulo 253 | 12 | 1024 = 4 × 253 + 12 |

Zero in the first channel tells us that 1024 is a multiple of 256. The reference weight is still 1024/4096 = 0.25. [Try the one-weight example](https://nmicic.github.io/int-llm-exact-inference/#ex=weight&n=4&zoom=0) to see all four channels needed by the bound for 0.25 × 1.0.

In a real matrix the runtime can first remove a common power of two from the weights. It restores the factor after recovering the dot product. The multiplication loop never needs to reconstruct each individual weight.

One original weight contributes to several INT8 planes. Caching them can cost more memory than the original checkpoint. [6]

## A dot product with three terms

A projection in a neural network contains many dot products of the form

$$
S=\sum_{j=1}^{K}w_jx_j.
$$

For a small teaching example, take

$$
w=[1001,-300,200],\qquad x=[700,401,-502].
$$

Then

$$
S=1001\times700-300\times401+200\times(-502)
=700700-120300-100400
=480000.
$$

All six operands and the result lie outside the signed INT8 range of −128 to 127. The GPU uses eight bits for the multiplier inputs, 32 bits for the channel sums and wider integers for reconstruction.

### Representing the inputs as residues

Use three residue channels, calculating the dot product modulo **256**, **255**, and **253**, respectively.

These are also the first three moduli selected by the repository's largest-first CRT planner. It accepts a candidate when it is coprime to the product already selected. [1]

For each modulus, replace an input with a small signed integer that has the same remainder. Modulo 256, for example,

$$
1001\equiv-23\pmod{256},\qquad700\equiv-68\pmod{256}.
$$

The small signed numbers preserve the remainder information needed by that channel. Addition and multiplication preserve congruence, so the dot product of the replacements has the same remainder as the original dot product.

The same calculation gives the following three rows.

| Modulus | Encoded weights | Encoded activations | INT32 sum | Remainder |
|---:|---|---|---:|---:|
| 256 | `[-23, -44, -56]` | `[-68, -111, 10]` | 5,888 | 0 |
| 255 | `[-19, -45, -55]` | `[-65, -109, 8]` | 5,700 | 90 |
| 253 | `[-11, -47, -53]` | `[-59, -105, 4]` | 5,372 | 59 |

Every multiplier input fits INT8. The local sums fit INT32. The three channels produce the remainder tuple **(0, 90, 59)**.

### Why the first channel returns zero

Take the first row. The three products add up to

$$
(-23)(-68)+(-44)(-111)+(-56)(10)=1564+4884-560=5888.
$$

That sum is exactly 23 × 256, so its remainder is zero. The full answer, 480,000, is also a multiple of 256. The two sums agree modulo 256 even though they have very different magnitudes. [Inspect the first channel](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=1&zoom=1).

### Why these moduli work together

All three moduli happen to be **composite**.

$$
256=2^8,\qquad255=3\times5\times17,\qquad253=11\times23.
$$

For the product of the moduli to give the full combined range, the moduli must be **pairwise coprime**. Each pair here has greatest common divisor 1.

## Why overflow still matters

A wrapping eight-bit counter retains a remainder modulo 256. Once the counter wraps, many different totals give the same reading. CRT keeps a separate remainder for each modulus. If a channel overflows and corrupts a remainder, the reconstruction can give the wrong answer.

On the GPU, the call to cuBLAS requests **signed INT8 inputs and INT32 accumulation**. [2]

A conservative bound for a channel containing *K* products is

$$
\left|\sum_j a_jb_j\right|\le K\cdot128^2.
$$

The planner checks this against the positive INT32 limit. For *K* = 2048, the bound is 33,554,432, well below 2,147,483,647. This path rejects an excessive dimension. [3] The next check is whether the channels together identify a unique answer.

## The range check that makes recovery exact

The three moduli give one residue class modulo their product

$$
M=256\times255\times253=16515840.
$$

That alone still permits infinitely many integers separated by *M*. To recover the intended signed integer, we need a bound.

For this example, a convenient bound is

$$
|S|\le\left(\sum_j|w_j|\right)\max_j|x_j|
=(1001+300+200)\times700
=1050700=B.
$$

We have

$$
M=16515840>2B=2101400.
$$

Therefore at most one integer in [−*B*, *B*] can match all three remainders. To see why, suppose two different integers in that interval matched. Their difference would be a nonzero multiple of *M*, yet its magnitude would be at most 2*B* < *M*. That is impossible.

The strict inequality matters. If *M* = 2*B*, the two endpoints −*B* and *B* have the same remainder. Choosing *M* > 2*B* guarantees uniqueness for every sum in the interval. A particular set of remainders can identify one sum sooner.

The example uses the actual magnitudes of its inputs. To cover future inputs, the inference planner uses the largest row sum of absolute weights in the matrix and the full signed range of the activation type. It accounts for any common power of two removed from the weights and restores that factor afterward. [3]

## Reconstructing 480,000

The first channel tells us that

$$
S\equiv0\pmod{256}.
$$

To also match the second residue, choose a multiple of 256 with remainder 90 modulo 255. Since 256 ≡ 1 (mod 255), one candidate is

$$
r=256\times90=23040.
$$

Consecutive answers matching these first two residues differ by

$$
P=256\times255=65280.
$$

Now include the third channel. We want

$$
23040+65280t\equiv59\pmod{253}.
$$

Reducing the two coefficients gives

$$
17+6t\equiv59\pmod{253},\qquad6t\equiv42\pmod{253}.
$$

Here *t* = 7 works, so

$$
r=23040+65280\times7=480000.
$$

How does the implementation find 7? The **modular inverse** of 6 modulo 253 is the integer 211 because

$$
6\times211=1266=1+5\times253.
$$

Multiply the remainder 42 by 211 and reduce modulo 253 to get 7. This step uses integer arithmetic throughout.

For a new remainder *a* modulo *m*, starting with representative *r* and prefix product *P*, the general step is

$$
t=((a-r)\,P^{-1})\bmod m,\qquad r\leftarrow r+Pt,
$$

where *P*⁻¹ means the modular inverse modulo *m*. Coprimality guarantees that this particular inverse exists. After each step, update *P* ← *Pm*.

The GPU implementation performs this kind of reconstruction using wider integer storage. It maps the final residue back to a signed answer, restores any extracted power-of-two factor, and applies the projection's specified fixed-point scaling. The Q16.16 path, whose activations are 32-bit integers with 16 fractional bits, also applies its INT32 saturation rule. [4]

### From the recovered dot product to the next activation

The raw sum is 480,000. If the weights are F12 codes and the activations are Q16.16 codes, the projection shifts that sum right by 12 bits and then clamps it to signed INT32. For this example the shift gives

$$
480000\mathbin{\text{>>}}12=117.
$$

The stored Q16.16 code is **117**, which represents 117/65536. The value fits INT32, so the clamp has no effect. The reference first expands the F12 weights to Q16.16 and shifts the sum by 16. Multiplying each weight code by 16 before that shift gives the same result. [4][5]

## Watch ambiguity disappear

[Start with no channels](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0) and use **Add channel** or the right arrow. Each row keeps the integers in the allowed interval that satisfy every remainder so far.

| Channels included | Combined modulus | Candidates in [−1,050,700, 1,050,700] |
|---|---:|---:|
| None | 1 | 2,101,401 |
| Modulo 256 | 256 | 8,209 |
| Modulo 256 and 255 | 65,280 | 32 |
| All three | 16,515,840 | **1** |

[Pause after two channels](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=2&zoom=0). Each surviving integer differs from its neighbor by 65,280. Hover over a mark or tap it to see the number. Adding modulus 253 leaves only **480,000**.

[Negate the activations](https://nmicic.github.io/int-llm-exact-inference/#ex=negative&n=3&zoom=0). The final representative is 16,035,840. Subtracting the combined modulus gives −480,000. An arithmetic right shift rounds toward negative infinity, so the stored code is −118.

The page checks the incremental merge against a textbook CRT formula and a direct sum. All three calculations use JavaScript `BigInt`. Pixel positions use floating point. The page also runs offline if you download [the standalone HTML file](https://github.com/nmicic/int-llm-exact-inference/blob/main/viz/index.html).

## From a teaching example to inference

One weight matrix has many rows. During prompt processing, or *prefill*, each row also applies to many token positions. Those independent dot products can share a plan for the whole matrix.

The three-term example needs three residue planes. In the TinyLlama runs, the two-byte checkpoint with Q16.16 state uses seven. The original Q16.48 weights use 13 to 15, depending on the matrix. [6] The runtime can cache weight planes or generate them as needed, with different memory and setup costs.

The mixed GPU policy uses batched projection work for prompt batches of 16 or more positions and direct integer kernels during single-token decode. CRT is a projection strategy within the inference engine. Other operations, such as normalization, attention, and the nonlinear functions, have their own integer implementations. [2][5]

### What “exact” means here

The reference is a **specified integer checkpoint and its arithmetic rules**. An optimized implementation has to reproduce each score, or logit, before the next token is chosen. On 64 TinyLlama prompts the packed CPU engine and both GPU byte-limb layouts each reproduced all 28,160,000 reference logits. [5][22]

Rounding at conversion and approximating nonlinear functions affect the model. On 768 WikiText-2 targets, the integer and PyTorch BF16 runs picked the same next token 750 times. That measures a different question from the comparison with the integer reference. [22]

### Why I use integer arithmetic

I can trace a mismatch to a weight code, an intermediate range or a rounding rule. I can also change the way a processor computes a dot product and use the same reference to check the result. That made it practical to try both CRT and byte decomposition on the same hardware.

Floating-point programs can also be deterministic under controlled execution conditions. IEEE 754 specifies individual operations. Changing the reduction order or using a fused operation can change the result of a larger calculation. [8]

## When byte decomposition was faster

The **byte-limb** method splits integers into base-256 digits, computes their cross-products, and combines them with shifts, additions and exact corrections. [7] Like the original Ozaki scheme, it splits values into parts for a narrow multiplier. Here the starting values are already integer codes. [15][19]

For example, 1001 = 4 × 256 + (−23). Those two signed bytes carry the value through their place in the expansion.

| Route | What the small values mean | How the result is recovered |
|---|---|---|
| CRT | Remainders modulo different coprime numbers. | Combine congruences, then select the signed result using its range bound. |
| Byte limbs | Components at known powers of 256. | Restore place values and apply the exact corrections. |

On the RTX 5090, byte limbs won **10 of 12** TinyLlama prefill comparisons. Cached CRT won twice, both at 256 prompt tokens with Q16.48 state. Its setup memory in those cases was 3.0 to 3.4 times that of cached byte limbs. [6]

Here is what changed for a whole request with the two-byte checkpoint. I timed a 64-token prompt followed by 32 decode steps on the RTX 5090 with the model already loaded. These are medians over ten requests per configuration. [17][22]

| Runtime and prefill method | Prefill (ms) | Whole request (ms) | GPU memory added at setup (GB) |
|---|---:|---:|---:|
| Integer, cached byte limbs | 3.70 | **53.89** | 3.71 |
| Integer, cached CRT | 5.94 | 56.08 | 8.64 |
| PyTorch BF16 | 4.22 | 93.30 | 2.54 |

Both integer runs use direct kernels to generate one token at a time. Decode accounted for about 93% of the byte-limb request. Switching from CRT to byte limbs saved about 2.2 ms overall. PyTorch BF16 took 1.73 times as long as the byte-limb run for this request, but it processed long prompts faster on this GPU. [Timing study](https://huggingface.co/blog/nmicic/int-llm-exact-inference)

## What the three examples have in common

The Euler probe exposed eleven units of error in a rotation. Shifting the Cunningham primes by one explained why their factors stayed aligned. In the dot product, counting the remaining candidates showed exactly when small remainders were enough to recover a wide sum. In each case I could check the result by looking at the integers along the way.

## Try the arithmetic yourself

The example uses Python integers for the wide arithmetic. It checks the INT8 input and INT32 accumulation limits explicitly.

`pow(P, -1, m)` computes an **integer modular inverse**. This syntax is available in Python 3.8 and later. [9]

```python
from math import gcd, prod

def centered(value, modulus):
    r = value % modulus
    return r - modulus if r >= (modulus + 1) // 2 else r

def crt_dot(weights, activations, moduli):
    weights, activations = tuple(weights), tuple(activations)
    moduli = tuple(moduli)
    if not moduli:
        raise ValueError("Need at least one modulus")
    if not weights or len(weights) != len(activations):
        raise ValueError("Need equally sized, nonempty input vectors")
    if len(weights) * 128 * 128 > 2**31 - 1:
        raise ValueError("The conservative INT32 channel bound is too large")

    bound = sum(map(abs, weights)) * max(map(abs, activations))
    combined_modulus = prod(moduli)
    if combined_modulus <= 2 * bound:
        raise ValueError("Need more moduli for this signed range")

    r, prefix = 0, 1
    trace = []
    for m in moduli:
        if not 2 <= m <= 256 or gcd(prefix, m) != 1:
            raise ValueError("Need pairwise-coprime moduli from 2 through 256")
        w8 = [centered(v, m) for v in weights]
        x8 = [centered(v, m) for v in activations]
        assert all(-128 <= v <= 127 for v in w8 + x8)

        local_dot = sum(a * b for a, b in zip(w8, x8))
        assert -(2**31) <= local_dot <= 2**31 - 1
        residue = local_dot % m
        correction = ((residue - r) * pow(prefix, -1, m)) % m
        r += prefix * correction
        prefix *= m
        trace.append((m, w8, x8, local_dot, residue, r))

    if r > combined_modulus // 2:
        r -= combined_modulus
    return r, trace

w = [1001, -300, 200]
x = [700, 401, -502]
moduli = [256, 255, 253]
answer, trace = crt_dot(w, x, moduli)

for m, w8, x8, local_dot, residue, partial in trace:
    print(f"mod {m}: dot={local_dot}, remainder={residue}, CRT={partial}")
print("exact answer:", answer)
assert answer == sum(a * b for a, b in zip(w, x)) == 480000

# The signed reconstruction works for a negative result as well.
negative, _ = crt_dot(w, [-v for v in x], moduli)
assert negative == -480000

# Two residue channels leave too many candidates in the allowed range.
try:
    crt_dot(w, x, moduli[:2])
except ValueError as error:
    print("two-modulus check:", error)
else:
    raise AssertionError("An insufficient modulus product was accepted")
```

Expected output

```text
mod 256: dot=5888, remainder=0, CRT=0
mod 255: dot=5700, remainder=90, CRT=23040
mod 253: dot=5372, remainder=59, CRT=480000
exact answer: 480000
two-modulus check: Need more moduli for this signed range
```

## Appendix · Reproducing the integer Euler calculation

Save this program as `euler_probe.c` alongside the pinned [fp_math.h](https://raw.githubusercontent.com/nmicic/int-llm/a68f11b739a04b54b044e768505b647af8aedcb4/fp_math.h).

```c
#include <stdio.h>
#include "fp_math.h"

int main(void) {
    fp_math_init();
    fixed_t c, s, c0, s0;
    fp_sincos(FP_PI, &c, &s);
    fp_sincos(0, &c0, &s0);
    printf("one=%lld\npi=%lld\ncos=%lld\nsin=%lld\nreal_residual=%lld\n",
           (long long)FP_ONE, (long long)FP_PI,
           (long long)c, (long long)s, (long long)(c + FP_ONE));
    printf("cos_zero=%lld\nsin_zero=%lld\n", (long long)c0, (long long)s0);
    return 0;
}
```

Compile and run the native and portable configurations separately.

```sh
cc -O2 -std=c99 euler_probe.c -o euler_probe
./euler_probe
cc -O2 -std=c99 -DFP_MATH_FORCE_PORTABLE euler_probe.c -o euler_probe_portable
./euler_probe_portable
```

Both configurations produced the same output.

```text
one=281474976710656
pi=884279719003552
cos=-281474976710667
sin=0
real_residual=-11
cos_zero=281474976710667
sin_zero=0
```

The explicit initialization runs before the call that uses `FP_PI`. The output consists of the stored integer codes.

### Two notes on this probe

The stored π, 884,279,719,003,552, is three units below 884,279,719,003,555, the nearest integer to π × 2⁴⁸. The probe does not see that difference, because the stored π cancels during argument reduction.

I also ran a double-precision comparison using CPython 3.13.18 and glibc 2.39 on x86-64 Linux.

```sh
python3 -c "import math; print(math.cos(math.pi) + 1, math.sin(math.pi))"
```

The real and imaginary components were

```text
0.0 1.2246467991473532e-16
```

That residual is smaller than the integer one above. I use the integer residual as a regression check across implementations.

## Code and sources

The source links below pin the inference code at `4c6b771`, the Euler implementation and animation at `a68f11b`, and the Cunningham code at `79c0869`. Each link contains the full commit ID.

1. [CRT planning and basic arithmetic — src/spike.hpp](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/src/spike.hpp).
2. [GPU projection dispatch and INT8/INT32 cuBLAS call — inference/gpu.cu](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/gpu.cu).
3. [Matrix range planning and accumulator checks — inference/plan.hpp](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/plan.hpp).
4. [Residue encoding and reconstruction — src/gpu_folded.cuh](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/src/gpu_folded.cuh).
5. [Reference equivalence and inference optimizations — inference/FAST.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/FAST.md).
6. [Numeric profiles and measured comparisons — inference/WIDTH.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/WIDTH.md).
7. [Byte decomposition kernels — inference/width.cuh](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/width.cuh).
8. [NVIDIA — Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html).
9. [Python documentation — pow](https://docs.python.org/3/library/functions.html#pow).
10. [Integer constants, initialization, and CORDIC — fp_math.h](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/fp_math.h).
11. [Euler identity test — fp_test.c](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/fp_test.c).
12. [Current Euler visualization implementation](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/viz/math/euler-complete-journey.html).
13. [p+1 positions and factor overlays](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/visualizations/p1-analysis/index.html).
14. [3D fold coordinate construction](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/visualizations/3d-fold/index.html).
15. [Source checkpoint and integer representation provenance](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/PROVENANCE.md).
16. [BF16 decoding and fixed-point checkpoint rounding](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/vendor/precision-ladder/tools/safetensors_to_mgwi.py).
17. [Release summary and request timings against PyTorch BF16 — README.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/README.md).
18. [Cunningham CPU sieve — `crt_combine`](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cpu/cc_gmp_v34_bit-vector_10.c#L916).
19. [Ootomo, Ozaki and Yokota — DGEMM on Integer Matrix Multiplication Unit](https://arxiv.org/abs/2306.11975).
20. [Ozaki, Uchino and Imamura — Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique](https://arxiv.org/abs/2504.08009).
21. [Mazumder, Calotoiu and Hoefler — FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693).
22. [Request latency tables — RESULTS.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/RESULTS.md).

For a separate implementation of the fixture checks, see the repository's [textbook CRT checker](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/validation/textbook.py). It uses Python arbitrary-precision integers and the direct CRT formula, giving readers another route to inspect the arithmetic.

**Verification.** The browser compares the incremental merge, the direct sum and the textbook CRT formula on the examples and 200 generated vectors. The Python example checks positive and negative sums and rejects an insufficient modulus product. Both C arithmetic backends produced the Euler results shown here. The performance figures come from the repository’s recorded measurements.

## How to cite this work

Cite the software release you used and include the [project repository](https://github.com/nmicic/int-llm-exact-inference). The [Zenodo archive](https://doi.org/10.5281/zenodo.25017343) lists the versions and their individual DOIs. The [citation guide](https://github.com/nmicic/int-llm-exact-inference/blob/main/citation.md) includes BibTeX.
