# Fast inference paths

The narrow checkpoint stores a signed 16-bit code per parameter. The scale is per tensor. Embeddings, norms and head use F11. The attention and feed-forward projection weights use F12. The reference computes each projected output from a signed-128 sum, applies the tensor scale and saturates to the Q16.16 state. The optimized engines must match all 32,000 logit entries. Equal top predictions alone would miss errors in lower-ranked entries. [Reference](q16_reference.cpp) · [Fixed-point operations](fixed_ops.hpp)

| GPU switch | Change |
|---|---|
| `words` | Pack rows into machine words and distribute direct decode reductions across warps |
| `norm` | Parallel integer RMSNorm and fuse the residual addition where applicable |
| `attend` | Parallelize head dot products and weighted value sums |
| `tables` | Evaluate SiLU and the softmax exponential using exact lookup values with arithmetic fallbacks |
| `cache` | Write projected keys and values directly into their cache rows |
| `limbs` | Replace residue encoding, residue GEMM and CRT reconstruction with byte planes, a stacked INT8 GEMM and exact recombination |

The measured configuration uses all six switches. The benchmark driver enables them for `cached` and `streamed`. The native runner retains explicit switches so older comparisons can be reproduced. A two-byte checkpoint expands to different device layouts. CUDA free-memory delta across setup includes allocations beyond the parameters, and does not measure the process's peak device usage.

At 64+32 the baseline integer GPU path took 86.68 ms. Enabling only word rows yielded 73.65 ms, only parallel normalization 78.49 ms, only attention 79.48 ms and only byte limbs 84.30 ms. Enabling the first five switches together yielded 56.08 ms. With limbs it reached 53.91 ms. The benefit of a switch depends on the other switches. [GPU ablations and hashes](../results/gpu-fast.json)

On the CPU, `q16-fast` unpacks weight rows at the precision each row requires. VNNI multiplies signed 16-bit weight and activation limbs. Accumulators widen before a checked bound is exceeded. Outlying cases use a scalar wide fallback. Bit packing reduces weight traffic during decode. Attention uses a magnitude check before the int64 shortcut and retains the signed-128 path. The exponential and SiLU tables contain outputs of the same integer functions used by the reference. Set `Q16_FAST_WIDTH=16` to measure unpacked rows. [CPU engine](q16_fast.cpp) · [Boundary tests](../validation/packed_edges.cpp)

The controls include direct and pure CRT projections, cached and streamed plans, reference CPU, unpacked CPU, and intermediate precisions. The release provides paired samples for the repeated whole-request measurements. [Reproduction](../docs/REPRODUCE.md) · [Width comparison](WIDTH.md)


## Why the outputs are identical

Each fast path reaches the reference's integers through an exact identity or a checked bound. None uses a tolerance.

- **Projection.** The reference computes `clamp((Σ w·2^(16−F)·x) >> 16)` in signed 128 bits. That equals `clamp((Σ w·x) >> F)`, and the inner sum fits int64 for int16 weights and int32 activations at these widths.
- **CPU limbs.** One VNNI step adds two products to an int32 lane. From the row's largest weight and the call's largest activation limb, the kernel knows how many steps a lane holds exactly and widens to int64 before that count. A row whose count is zero, or whose high activation limb does not fit int16, takes the int64 loop.
- **CPU packing.** A packed field holds the two's-complement low bits of its weight at the width its row needs. The edge test unpacks every test row with the scalar reader and the AVX-512 reader and compares both with the source.
- **GPU byte limbs.** A weight is `256·t1 + t0` with signed bytes, which holds for codes up to 32,639. The loader refuses a larger code. Activation bytes pass through an XOR that makes them signed, and a per-row sum of the weights restores the offset. Each of the eight INT8 plane sums has magnitude at most K·128², which is below 2³¹ for every matrix here. Recombination is shifts and additions in 64 bits.
- **GPU direct rows.** `words` stores the same codes in 32-bit words. The loader checks a row-L1 bound that keeps every partial sum inside the split 64-bit accumulators for any int32 input.
- **Attention.** On the GPU the 64 products of a score are split into low and high halves, summed apart in 64 bits and joined before the shift. On the CPU they are added in int64 only when `64·max|q|·max|key|` fits. Otherwise the signed-128 loop runs. Value sums add the reference's terms in another order.
- **Tables.** Each entry is the result of the shared integer function for that argument, computed at start-up. An argument outside a table calls the function.
- **Norm.** For a power-of-two width the mean of squares is a shift of a nonnegative number, equal to the reference's truncating division.
- **Q16.48 limbs.** Eight activation bytes and two weight bytes give 16 plane sums under the same INT32 bound. Everything after the GEMM is arithmetic modulo 2¹²⁸, like the reference's accumulator, so no range certificate is needed. A weight off its row's grid stays whole in the sparse tail and is multiplied in 128 bits.
- **CRT.** Each matrix gets enough moduli for its largest row L1 norm times any activation of the state's width. The planner refuses a matrix whose sum could leave 128 bits.

The CPU and CUDA edge programs test these bounds at the signed limits. [CPU edges](../validation/packed_edges.cpp) · [CUDA edges](../validation/fast_edges.cu) · [Limb and row kernels](width.cuh) · [CRT planner](plan.hpp)

## Original wide weights

Set `INFER_FAST=limbs` with the wide GPU runner for batched Q16.48 projection, or select `wide-cuda` in the generation driver. Sixty-four-bit activations split into eight byte planes. A wide MGW matrix uses a per-row integer grid and sparse exact corrections. The separate CPU backend `cpu-digits` uses that lossless representation with VNNI and batches prompt positions. `cpu-digits-serial` provides a token-major control using the same weights and arithmetic. Both compute the prompt vocabulary head once. [Measured comparisons](WIDTH.md) · [CPU implementation](wide_cpu.inc)
