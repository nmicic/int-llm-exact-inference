# Which arithmetic wins at which width?

TinyLlama has 22 layers, 201 tensors and 1,100,048,384 parameters. A weight file format determines how the checkpoint is loaded. A numeric format and kernel determine how the loaded model runs. In a storage control, the same Q16.48 CUDA kernel took 57.58 ms for a 64-token prefill and approximately 6.78 ms per decode step whether its weights came from a preconverted MGW or were converted from SafeTensors at startup. [Paired storage controls](../results/inference.json)

| Checkpoint and state | Projection arithmetic | Comparison |
|---|---|---|
| BF16 SafeTensors, BF16 weights and state | Native PyTorch BF16 runtime with SDPA | Practical floating-point baseline |
| F11/F12 MGWI, Q16.16 state | Signed-int16 weight codes, signed-int32 activations, KV and intermediates. Each weight tensor has 11 or 12 fractional bits. | Fast integer engine and signed-128 reference |
| F11/F12 MGWI, Q16.48 state | The same stored two-byte weights with wider intermediates | Separates weight width from activation precision |
| MGW, Q16.48 weights and state | Signed-int64 operands, full wide accumulation before the fixed-point shift | Original integer reference |
| F16 fixed-point weights in signed int32 | Q16.16 or Q16.48 state | Intermediate width controls in the original sweep |

“F16” in the last row means 16 fractional bits in an integer. The number of bytes on disk, bytes in resident weight layouts and total device-memory delta are three different measurements. The F11/F12 file has essentially the same size as the BF16 SafeTensors file. Each integer runtime can repack it differently in memory.

## Two-byte checkpoint

The GPU batches a single sequence's prompt positions. At 16 or more positions, the mixed policy uses INT8 GEMM for layer projections. Decode uses direct integer kernels on packed rows. With byte limbs the high and low signed weight bytes and four activation bytes give eight partial products in one stacked cuBLAS GEMM. Integer shifts, additions and a row correction reconstruct the exact dot. The loader checks the high-byte range needed for this particular checkpoint. The CRT variant uses seven residue products and a signed reconstruction. Both use integer Tensor Cores for batched matrix products. Fixed-point norm, RoPE application, attention, the MLP and the head run in CUDA kernels. Setup prepares tables and weight layouts on the host/device. During generation the host receives a logit vector, selects the greedy ID and feeds it back. [GPU implementation](gpu.cu) · [Limb arithmetic](width.cuh)

| 5090, all other fast options enabled | CRT residues | Byte limbs |
|---|---:|---:|
| 64-token prefill, cached | 5.926 ms | 3.700 ms |
| 256-token prefill, cached | 12.167 ms | 11.758 ms |
| 64-token prefill, streamed | 8.630 ms | 6.477 ms |
| 256-token prefill, streamed | 17.078 ms | 14.941 ms |
| CUDA setup delta, cached, 64+32 | 8.64 GB | 3.71 GB |
| CUDA setup delta, streamed, 64+32 | 3.79 GB | 1.79 GB |

These are medians from the original fast-kernel sweep. At 64+32, direct projections throughout with the other five fast options took 62.84 ms, cached CRT took 56.08 ms, and cached byte limbs took 53.91 ms. All hashes agree. At 256+8 the margin between cached CRT and byte limbs was only 0.43 ms per whole request. Timing variability matters at that scale. The original, unoptimized mixed CRT path took 86.68 ms at 64+32. Most of the final latency saving came from the direct decode kernel and other transformer operations. [GPU ablations](../results/gpu-fast.json)

The Ryzen CPU uses OpenMP across rows, lossless bit packing and two-limb AVX-512 VNNI projections. It widens partial sums according to checked magnitude bounds and falls back to wider arithmetic when required. An unpacked int16-row control took 1.431 s for 64+32, compared with 0.932 s for packed rows and 8.186 s for the signed-128 reference. BF16 took 1.831 s. Its 98 ms prefill beat the packed CPU's 131 ms, while integer decode took 25.0 vs 54.1 ms per step. Decode length changes the overall advantage. [CPU measurements](../results/cpu-fast.json) · [Dot-product implementation](packed_dot.hpp)

## Wide checkpoint

Each of the 155 matrix plans certifies its inner dimension, accumulator range, common weight shift and largest absolute row sum. The implementation uses 13 residue channels on 33 matrices, 14 on 116, and 15 on six. The mixed GPU policy uses CRT for a long prefill and compact direct arithmetic for decode. For six prompt tokens it selects direct compact arithmetic throughout. Pure CRT also applies the residue method to single-token steps. Each GPU runner checks the signed CPU reference. [Range calculation](plan.hpp) · [Earlier end-to-end wide measurements](../results/inference.json)

In the new 64+8 measurements, all-direct took 112.03 and 112.08 ms, all-CRT took 100.65 and 100.64 ms, compact direct took 89.07 and 89.23 ms, and mixed took 41.02 ms in each order. The CPU produced the same 2,304,000 logit bytes as every GPU method. CRT is useful here against direct wide integer arithmetic. The fresh PyTorch BF16 CUDA graph control completed the same shape in 26.41 ms. For the wide model on the Ryzen, the 64+8 direct and CRT implementations took 11.81 and 20.15 seconds respectively. The full-model CRT weight planes alone occupy 14.50 GB. The small-cache projection comparison below has a different memory-access pattern. [Wide GPU rerun](../results/wide-rerun.json) · [New BF16 comparison](../results/wide-bf16.json) · [Earlier CPU and BF16 controls](../results/inference.json)

## Resident projection fixture

The original experiment uses the layer-zero 256 × 2,048 key projection and six actual normalized embeddings. A common shift of 14 bits yields a 92-bit signed window, covered by the 95-bit product of 12 pairwise-coprime moduli. CPU direct sums, textbook CRT and the fixture agree at all 1,536 positions on the full signed sums and shifted outputs. On the RTX 5090, batch 24 was the first tested win for the original CRT kernel in both sweep orders. Finer sweeps put the crossover near 21–23. At batch 128, six isolated sweeps gave 2.71–2.87× relative to direct wide arithmetic. Back-to-back calls gave 2.44–2.48×. With division-free encoding/reconstruction the isolated batch-128 ratios rose to 4.71–4.95×. Single-token and full-model results require their own measurements. [Projection measurements](../results/projection-review) · [Exactness and mutation checks](../validation/textbook.py)

## Wide digit decomposition

The separate `wide-digits` executable represents the original wide projection weights with a narrow main plane and a sparse exact correction. It preserves the Q16.48 weight values, whereas the F11/F12 MGWI defines a separately rounded checkpoint. The experiment includes a direct CUDA row kernel and a cuBLASLt INT8 digit implementation. Its cold sweep traverses all 155 matrices once per logical decode step. The FP16 cuBLAS controls measure the same matrix shapes with floating-point arithmetic. The 14-residue dummy GEMMs time only the GEMM work for a fixed pass count. That row cannot stand in for the end-to-end mixed CRT policy. The fresh 155-matrix sweep took 2.19 ms with direct narrow rows, 4.65 ms with INT8 digit GEMM, and 2.21 ms with the fastest tested FP16 layout. All four integer implementations agreed on the projection gate. [Sweep and method](../results/wide-digit-sweep.txt) · [Experiment source](../experiments/wide-digits/narrow_gemv.cu) · [Reproduction](../docs/REPRODUCE.md)
