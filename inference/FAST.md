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


## Original wide weights

Set `INFER_FAST=limbs` with the wide GPU runner for batched Q16.48 projection, or select `wide-cuda` in the generation driver. Sixty-four-bit activations split into eight byte planes. A wide MGW matrix uses a per-row integer grid and sparse exact corrections. The separate CPU backend `cpu-digits` uses that lossless representation with VNNI and batches prompt positions. `cpu-digits-serial` provides a token-major control using the same weights and arithmetic. Both compute the prompt vocabulary head once. [Measured comparisons](WIDTH.md) · [CPU implementation](wide_cpu.inc)
