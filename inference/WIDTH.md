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

## CRT and byte limbs across widths

These are whole-model **prefill** times on the RTX 5090 for one sequence, in milliseconds. “Two-byte/Q16.48” uses the separately rounded F11/F12 MGWI with wide state. “Original/Q16.48” uses the full MGW. Its limb path derives a row grid and adds back the exact sparse tail. The six cells in each layout column represent distinct combinations of prompt length and numeric format. Each timing pools ten requests in two opposing orders, with identical logits required against the relevant CPU oracle. [Raw pairs, memory counters and hashes](../results/prefill-methods.json) · [Fresh CPU oracle hashes](../results/wide-cpu-oracles.json)

| Checkpoint / state | Prompt tokens | CRT cached | Limbs cached | CRT streamed | Limbs streamed |
|---|---:|---:|---:|---:|---:|
| Two-byte / Q16.16 | 64 | 5.89 | **3.69** | 8.68 | **6.41** |
| Two-byte / Q16.16 | 256 | 12.17 | **11.77** | 17.11 | **14.94** |
| Two-byte / Q16.48 | 64 | 10.05 | **6.19** | 15.51 | **8.69** |
| Two-byte / Q16.48 | 256 | **28.28** | 30.78 | 35.79 | **33.20** |
| Original / Q16.48 | 64 | 11.72 | **7.96** | 23.21 | **11.34** |
| Original / Q16.48 | 256 | **30.96** | 33.95 | 44.05 | **37.05** |

Limbs won **10/12**, including **6/6 streamed comparisons**. The earlier sweep covered ten pairs and found the same eight winners among those ten. The two new pairs use streamed CRT on the original wide weights. That implementation keeps the raw wide decode representation, while streamed limbs keep compact decode weights. The table compares prefill only. Whole-request figures for that pair include different direct decode layouts. [Earlier sweep](../results/gpu-wide.json)

| Device setup delta at 64+8, decimal GB | CRT cached | Limbs cached | CRT streamed | Limbs streamed |
|---|---:|---:|---:|---:|
| Two-byte / Q16.16 | 8.61 | 3.68 | 3.76 | 1.76 |
| Two-byte / Q16.48 | 13.02 | 4.22 | 2.39 | 2.31 |
| Original / Q16.48 | 16.32 | 4.72 | 9.05 | 2.81 |

![Ratio of CRT prefill time to byte-limb prefill time on the RTX 5090 for the twelve measured configurations](../publication/prefill-methods.png)

The **2.3–3.5×** memory ratio describes the three **cached 64-token** cases. With streamed two-byte weights and wide state the ratio was only **1.04×**. At the two 256-token CRT wins, CRT used 13.13 vs 4.37 GB and 16.45 vs 4.87 GB. The counter measures the change in free GPU memory across setup.

The narrow-state limb method uses 2 weight bytes × 4 activation bytes. The wide-state version uses 2 × 8. The original weights get a row-specific power-of-two grid plus exact corrections. The final wide recombination works modulo 2¹²⁸, and the GEMM checks the INT32 partial-sum bound. For original MGW matrices the CRT planner uses 13 moduli for 33 matrices, 14 for 116 and 15 for six. The pass count depends on the operand ranges. [CUDA projection code](width.cuh) · [CRT range planner](plan.hpp)

CUPTI measured 8.93 ms of CRT GEMM kernels and 3.91 ms of limb GEMM kernels for the original weights at 64 prompt tokens. At 256 those times were 13.10 and 13.93 ms. The latter case also spent 3.71 ms on CRT reconstruction versus 5.33 ms on limb recombination. Smaller cached planes reduce the weight bytes involved. The stage trace records time and launch counts. Establishing DRAM-bandwidth saturation would require hardware counters. [Trace summaries](../results/wide-method-dispatch.json)

## Original Q16.48 requests

Mixed dispatch uses the chosen batched projection at 16 or more prompt positions and direct integer decode. In the first release the 64+8 request took 112.04 ms all-direct, 89.18 ms compact direct, 100.64 ms pure CRT and 41.02 ms mixed CRT. The new configurations and fresh 64+8 BF16 control are below. [Earlier full-model timings](../results/wide-rerun.json) · [Current paired timings](../results/prefill-methods.json)

| Request | Cached CRT | Cached limbs | Streamed CRT | Streamed limbs | PyTorch BF16 |
|---|---:|---:|---:|---:|---:|
| 64+8 | 40.98 ms | **37.24 ms** | 77.45 ms | 40.69 ms | 26.49 ms |
| 256+8 | **70.32 ms** | 72.62 ms | 107.83 ms | 75.67 ms | 31.48 ms |

## Resident projection fixture

The original experiment uses the layer-zero 256 × 2,048 key projection and six actual normalized embeddings. A common shift of 14 bits yields a 92-bit signed window, covered by the 95-bit product of 12 pairwise-coprime moduli. CPU direct sums, textbook CRT and the fixture agree at all 1,536 positions on the full signed sums and shifted outputs. On the RTX 5090, batch 24 was the first tested win for the original CRT kernel in both sweep orders. Finer sweeps put the crossover near 21–23. At batch 128, six isolated sweeps gave 2.71–2.87× relative to direct wide arithmetic. Back-to-back calls gave 2.44–2.48×. With division-free encoding/reconstruction the isolated batch-128 ratios rose to 4.71–4.95×. Single-token and full-model results require their own measurements. [Projection measurements](../results/projection-review) · [Exactness and mutation checks](../validation/textbook.py)

## Wide digit decomposition

The separate `wide-digits` executable represents the original wide projection weights with a narrow main plane and a sparse exact correction. It preserves the Q16.48 weight values, whereas the F11/F12 MGWI defines a separately rounded checkpoint. The experiment includes a direct CUDA row kernel and a cuBLASLt INT8 digit implementation. Its cold sweep traverses all 155 matrices once per logical decode step. The FP16 cuBLAS controls measure the same matrix shapes with floating-point arithmetic. The 14-residue dummy GEMMs time only the GEMM work for a fixed pass count. That row cannot stand in for the end-to-end mixed CRT policy. The fresh 155-matrix sweep took 2.19 ms with direct narrow rows, 4.65 ms with INT8 digit GEMM, and 2.21 ms with the fastest tested FP16 layout. All four integer implementations agreed on the projection gate. [Sweep and method](../results/wide-digit-sweep.txt) · [Experiment source](../experiments/wide-digits/narrow_gemv.cu) · [Reproduction](../docs/REPRODUCE.md)

## Wide CPU integration

`build/wide-cpu` provides `cpu-digits` for batched prefill and `cpu-digits-serial` for token-major prefill. Both use the same wide weights, row-grid packing, VNNI digit dot products, exact tail correction, normalization, rotary embedding and causal KV state. The portable build uses a scalar dot fallback. The two modes compute only the final prompt vocabulary head, which isolates the effect of batching.

On the Ryzen 7 7700 with eight pinned threads, batching reduced 64-token prefill from 2,783 to 809 ms and 256-token prefill from 11,510 to 3,585 ms. With 64+32, direct wide decode took 47.08 ms/step against 53.66 ms/step for PyTorch BF16. The whole request took 2.315 vs 1.815 s. With 256+8 the whole request took 3.983 vs 0.763 s. [Raw pairs](../results/wide-cpu-methods.json) · [Full report](../RESULTS.md)
