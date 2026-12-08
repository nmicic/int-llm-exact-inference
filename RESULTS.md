# TinyLlama exact integer inference · validation report

On the measured RTX 5090 and Ryzen 7 7700, the two-byte TinyLlama checkpoint with Q16.16 state beat the native PyTorch BF16 control for both tested request shapes. The largest gains came on the decode-heavy 64+32 request. The integer engine reproduces the specified fixed-point model exactly. On 768 held-out labels its top choice differed 18 times from PyTorch BF16 on the RTX 5090 and 8 times from an FP32 evaluation of the original checkpoint.

## Request latency

The numbers below come from fresh builds and alternating-order measurements. Latencies are milliseconds. Prefill and decode columns are phase medians. The whole-request median uses the sum of each individual sample's phases. Each row has ten measured requests over two rounds, each with two warmups. The GPU uses CUDA graphs on both sides. The CPU uses eight physical cores. The checkpoints were already resident. [GPU pairs and output hashes](results/narrow-gpu.json) · [CPU pairs and output hashes](results/narrow-cpu.json)

| Machine | Prompt + steps | Engine | Prefill | Decode / step | Whole request | CUDA setup delta |
|---|---|---|---:|---:|---:|---:|
| RTX 5090 | 64+32 | Cached byte limbs | 3.70 | 1.568 | 53.89 | 3.71 GB |
| | | Streamed byte limbs | 6.40 | 1.566 | 56.50 | 1.79 GB |
| | | Cached CRT, optimized decode | 5.94 | 1.567 | 56.08 | 8.64 GB |
| | | PyTorch BF16 | 4.22 | 2.784 | 93.30 | 2.54 GB |
| RTX 5090 | 256+8 | Cached byte limbs | 11.77 | 1.658 | 25.04 | 3.75 GB |
| | | Streamed byte limbs | 14.94 | 1.658 | 28.21 | 1.83 GB |
| | | Cached CRT, optimized decode | 12.16 | 1.658 | 25.42 | 8.68 GB |
| | | PyTorch BF16 | 7.40 | 3.016 | 31.53 | 2.57 GB |
| Ryzen 7 7700 | 64+32 | Packed integer | 131.73 | 25.058 | 933.71 | — |
| | | PyTorch BF16 | 98.39 | 53.764 | 1,818.47 | — |
| Ryzen 7 7700 | 256+8 | Packed integer | 517.53 | 25.558 | 722.32 | — |
| | | PyTorch BF16 | 296.16 | 58.132 | 761.18 | — |

The 64+32 speed ratios are 1.731× for cached GPU and 1.948× for CPU. At 256+8 they shrink to 1.259× and 1.054×. BF16 wins the 256-token prefill on both devices. Direct decode accounts for about 93% of the 64+32 cached integer GPU request. The difference between the two cached integer prefill methods contributes about 2.2 ms of that request. Host RAM, checkpoint file size, post-setup GPU allocations and peak GPU memory describe distinct resources.

A clean-build rerun on the same hosts pooled 30 new requests per engine and shape across three sessions. At 64+32, cached integer and BF16 took 53.88 and 93.23 ms on the GPU (1.730×), and packed integer and BF16 took 933.56 and 1,818.89 ms on the CPU (1.948×). At 256+8 the ratios were 1.257× and 1.064×. Three other 64-token prompts gave ratios of 1.727–1.732× on the GPU and 1.948–1.966× on the CPU. These extra prompts were timed only. The original 64-prompt exactness suite was rerun separately against fresh references. [Session and prompt samples](results/repeatability)

On the Ryzen, PyTorch runs this model faster in BF16 than in FP32. One further session of the same harness measured 4,418 ms for 64+32 and 1,739 ms for 256+8 in FP32, against 1,801 and 762 ms in BF16 and 933 and 721 ms for the packed integer engine. [FP32 control samples](results/control-fp32-cpu.json)

The earlier optimization sweep reported 53.91 vs 93.37 ms on the GPU and 932.03 vs 1,830.81 ms on the CPU for 64+32. Its 256+8 cached GPU result was 25.02 vs 31.47 ms. Those files include configurations that lost, including the initial CRT path, individual switches, streamed residues, reference CPU, and plain int16 rows. The timing comparisons above are a new run of the same experiment. Saved reports that cite the same measurements count as one source of timings. [Original GPU ablations](results/gpu-fast.json) · [Original CPU controls](results/cpu-fast.json)

## Method comparison on the RTX 5090

A new release build tested three combinations of weight and state formats, two prompt lengths and two weight-plane layouts. **Byte limbs won ten of twelve prefill comparisons.** A repeat run produced the same twelve winners, with all 24 prefill medians within 0.75% of the first measurement. [Repeat samples](results/repeatability/prefill-methods.json) This reproduces the eight wins in the original ten-pair comparison and fills in both missing streamed CRT cases. For the original Q16.48 model, streamed CRT versus streamed limbs took **23.21 vs 11.34 ms** at 64 tokens and **44.05 vs 37.05 ms** at 256. All integer measurements matched the corresponding fresh serial CPU logit file. [Full timing matrix](inference/WIDTH.md) · [Raw samples](results/prefill-methods.json) · [CPU hashes](results/wide-cpu-oracles.json)

CRT won both **cached Q16.48 cases at 256 tokens**. Prefill took 28.28 vs 30.78 ms with two-byte weights, and 30.96 vs 33.95 ms with original wide weights. The price was 3.0–3.4× the device setup delta. At 64 tokens the cached memory reduction with limbs ranged from 2.34× to 3.46×. Under streaming, two-byte weights with Q16.48 state used 2.39 GB for CRT and 2.31 GB for limbs. The memory ratio depends on the layout.

A full Q16.48 **64+8 request** on the GPU took **37.24 ms with cached byte limbs**, **40.98 ms with mixed CRT**, and **26.49 ms with PyTorch BF16**. Tracing the original-model cached prefill shows the GEMM portion switching from a large limb advantage at 64 tokens (3.91 vs 8.93 ms) to a small CRT advantage at 256 (13.10 ms CRT vs 13.93 ms limbs). Weight traffic is a plausible contributor. The trace measures elapsed kernel time and leaves bandwidth utilization unmeasured. [Stage times and launch counts](results/wide-method-dispatch.json)

## Numerical identity and prediction quality

The numerical oracle runs token-major C++ and accumulates projection products in signed 128-bit integers. We compared the SHA-256 of every complete logit file from that reference, the packed CPU engine, cached GPU limbs and streamed GPU limbs. The 64 distinct prompts range from 1 to 256 tokens. Thirty-two follow original WikiText continuations for 24 prediction positions each. Thirty-two synthetic sequences exercise greedy decode, unusual token IDs, and lengths on either side of the dispatch threshold. All four implementations agree on all **880 × 32,000 = 28,160,000** signed logits per implementation. After adding Q16.48 limb support, a fresh build replayed all 64 cases with cached and streamed Q16.16 CUDA. Both digest files matched the original release byte for byte. A separate test checks forced-token alignment by recomputing each prefix from scratch. [Per-case digests](results/exactness) · [Verifier](evaluation/verify.py) · [Teacher-forcing check](validation/teacher.py)

The manifest stops at 256 prompt tokens. A further gate runs seeded token prompts of 257, 511, 512, 1,000 and 2,047 positions, each with one decode step. The packed CPU engine, cached GPU limbs, streamed GPU limbs and the int64 CPU path all matched the signed-128 reference on the ten logit vectors. Both machines produced the same reference digests. [Ryzen digests](results/long-prompts-ryzen.json) · [RTX 5090 digests](results/long-prompts-rtx5090.json) · [Gate](validation/long_prompts.py)

For quality we used the same 32 WikiText-2 raw test windows and tokenizer in both models. Native PyTorch BF16 scored the full causal sequences in SDPA. Each fixed-point prediction consumed precisely the same history through its KV cache. Scores use natural logs and the original next-token labels.

| Metric on 768 labels | PyTorch BF16 on RTX 5090 | Q16.16 integer |
|---|---:|---:|
| Mean negative log-likelihood, nats/token | 2.85090 | 2.85225 |
| Sample perplexity | 17.3033 | 17.3267 |
| Correct next-token top choices | 323 / 768 | 323 / 768 |

The two models chose the same top token **750/768 (97.66%)**. Mean KL(BF16 ∥ integer) was 0.000600 nats/token. The paired change in NLL was +0.00135 nats/token, with a 95% window-resampled bootstrap interval of −0.00205 to +0.00495. The small test suggests close behavior on these windows. It leaves broad language quality and chat behavior open. The comparison includes weight rounding, reduced-state precision and fixed-point operations together. [Per-window scores and method](results/quality.json) · [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

Floating executions of the checkpoint also differ from each other. We scored the same 768 labels in FP32 and BF16 on three devices, and in FP16 on the RTX 5090. FP32 chose the same token at every label on the RTX 5090, on its host CPU and on the Ryzen. Against that reference the fixed-point model differed at **8** labels. BF16 differed at 12 on the RTX 5090, at 13 on its host CPU and at 8 on the Ryzen. The 18 differences above compare the fixed-point model with the RTX 5090's BF16 run. In mean NLL the fixed-point model lies 0.0012 nats above FP32, and the largest absolute BF16 difference from the same device’s FP32 value was about 0.00062 nats/token. [Pairwise counts for all eight configurations](results/float-agreement.json) · [Method](evaluation/float_agreement.py)

| Top choices equal, of 768 | Fixed-point | FP32 | BF16, RTX 5090 |
|---|---:|---:|---:|
| FP32, each of the three devices | 760 | 768 | 756 |
| BF16, RTX 5090 | 750 | 756 | 768 |
| BF16, Ryzen 7 7700 | 756 | 760 | 758 |
| BF16, RTX 5090 host CPU | 753 | 755 | 757 |
| FP16, RTX 5090 | 760 | 766 | 758 |

The 768-token quality sample used contexts of 8 to 119 tokens. Across 64 longer WikiText-2 windows, each with 511 next-token predictions, mean KL divergence from FP32 was 0.001250 for v0.1.0 and 0.000330 for PyTorch BF16. The v0.1.0 attention calculation rounds down each weighted value before adding. Rounding down once after summing reduced KL to 0.000309 on the same windows. This changes the logits and is planned for the next version.

## What executed

The release GPU trace on 64+32 contains 33 graph replays per engine. Integer prefill launched **154 CUTLASS signed-INT8 Tensor Core GEMMs**, 154 limb recombinations and a direct integer vocabulary head. The 32 decode steps used 4,960 direct packed-row projection kernels, or 155 per step. The BF16 control launched 154 BF16 Tensor Core GEMMs in prefill and BF16 matrix-vector kernels in decode. Both paths copied all 33 logit vectors back across the device boundary for greedy feedback. Integer values are widened to the common file format on the host. The trace is an execution check. All headline times came from unprofiled runs. [Release dispatch counts](results/narrow-dispatch.json) · [Earlier residue dispatch](results/width-dispatch.json)

The Ryzen executes the full transformer locally. The fast projection path uses AVX-512 VNNI with checked partial-sum limits. Packing by row cuts weight traffic during decode. In the native CPU kernel tests, 2,128 projections and 494,600 outputs matched their signed-128 controls. The portable scalar edge build also passed on Apple silicon. The CUDA edge run matched all 360 Q16.16 byte-limb dots, 600 Q16.48 byte-limb dots including sparse tails and wrapping 128-bit sums, 170 word-row cases, and the norm, attention and table output checks. [CPU and GPU gates](validation) · [Arithmetic provenance](PROVENANCE.md)

## Original wide model

We also rebuilt the original eight-byte Q16.48 MGW. Every tested wide GPU backend matched the CPU oracle's nine full logit vectors on each of the two prompts. The earlier all-direct, compact and CRT comparison below gives pooled medians of fourteen requests per integer cell, seven in each order. The BF16 control has seven measurements with reused graph I/O. [64+8 samples](results/wide-rerun.json) · [6+8 samples](results/wide-short.json) · [BF16 samples](results/wide-bf16.json)

| GPU request | All-direct wide | Compact direct | Pure CRT | Mixed CRT/direct | PyTorch BF16 |
|---|---:|---:|---:|---:|---:|
| 64+8 | 112.04 ms | 89.18 ms | 100.64 ms | **41.02 ms** | 26.41 ms |
| 6+8 | 63.28 ms | **37.65 ms** | 96.84 ms | 37.67 ms | 25.29 ms |

At 64+8, mixed CRT/direct is **2.73×** faster than the wide all-direct implementation and **2.17×** faster than compact direct. At six prompt tokens, mixed selects compact direct throughout. CPU full-model CRT also lost to threaded wide direct in the original run. The later head-to-head measurements above identify the 256-token cached Q16.48 cases where CRT retained its prefill advantage. [Width study](inference/WIDTH.md)

An additional wide representation exploits the short significands of the BF16-derived weights. It stores a narrow main plane and exact sparse corrections. Our fresh 155-matrix projection sweep compared 3,409,920 outputs from four optimized implementations with the serial exact kernel, and also checked 40 serial cases against the host oracle. All agreed. The best observed sweep times were 5.70 ms for split-K int64, 4.65 ms for exact INT8 digit GEMM, 2.19 ms for a direct narrow row kernel and 2.21 ms for one FP16 cuBLAS layout. These are **best-of-five projection sweeps**, with tuned launch shapes and no attention or token feedback. The small direct/FP16 difference is within the range where repeated sweeps matter. A second fresh sweep measured 2.187 ms for narrow rows, 2.213 ms for FP16 and 18.886 ms for 14 separate dummy residue GEMMs. Those dummy launches omit encoding and reconstruction and use a different GEMM layout from the end-to-end CRT runner. A full cached-wide decode trace attributed 2.52 ms per step to its existing compact projection kernels. The row sweep times projections alone. The following CPU experiment measures the full token loop. [Repeated sweep](results/wide-digit-sweep-rerun.txt) · [Compact decode trace](results/wide-method-dispatch.json) · [Earlier sweep](results/wide-digit-sweep.txt) · [Kernel source](experiments/wide-digits)

### Wide CPU decode and batched prefill

We rebuilt the earlier four-prompt CPU prototype and timed its threaded oracle and VNNI modes in three interleaved runs each. The medians were **162.79 and 47.28 ms/token**, within 1% of the originally reported 162.5 and 47.0. All six timing runs matched 80/80 expected generated tokens. Four separate traced runs produced identical per-forward logit hashes on all 102 forwards. This benchmark uses OpenMP core placement. The whole-request table below uses a fixed eight-core affinity mask and different prompts. [Timing and trace digests](results/wide-cpu-prototype.json) · [Prototype source](experiments/wide-digits/llama_narrow.c)

The wide CPU engine now runs inside the same whole-request harness as the other implementations. It losslessly repacks 1,034,420,224 projection weights. Exactly 9,368,950 entries (0.9057%) use the sparse correction. The projection layout accounts for 2,187,961,992 bytes, or 2.115 bytes per projection weight. That excludes the original mapped checkpoint, embeddings, KV cache, runtime buffers and allocator overhead. The source MGW remains 8,800,406,496 bytes. The two-byte F11/F12 file in the headline is a separately rounded checkpoint.

The batched path runs one layer across the prompt, reuses small groups of weight rows across up to 16 tokens, and applies causal attention to each available prefix. The token-major control uses the same digit arithmetic, eight threads, and one vocabulary-head evaluation at the end of prefill. Both modes use direct VNNI decode. All output bytes matched the original wide CPU oracle. The table gives pooled medians from six requests in two opposing orders, one warmup per process. Seven additional prompts at lengths 1, 3, 15, 16, 17, 33 and 65 checked greedy and teacher-forced continuation across tile boundaries. The batched and token-major engines each matched the serial wide oracle on 896,000 additional logits. [Per-prompt gates](results/wide-cpu-prefixes.json) · [Paired CPU samples and packing census](results/wide-cpu-methods.json) · [CPU implementation](inference/wide_cpu.inc)

| Ryzen 7 7700 | Engine | Prefill, ms | Decode, ms/step | Whole request, ms |
|---|---|---:|---:|---:|
| 64+32 | Wide integer, batched | 809.26 | 47.08 | 2,315.34 |
| | Wide integer, token-major | 2,783.39 | 46.92 | 4,287.00 |
| | PyTorch BF16 | 98.09 | 53.66 | 1,814.89 |
| 256+8 | Wide integer, batched | 3,584.58 | 49.76 | 3,982.75 |
| | Wide integer, token-major | 11,510.27 | 49.73 | 11,908.06 |
| | PyTorch BF16 | 297.19 | 58.32 | 763.30 |

Batching accelerated wide integer prefill **3.44×** at 64 positions and **3.21×** at 256. Wide integer decode led BF16 on both shapes. BF16 completed both whole requests sooner because its prefill was much faster. The two-byte/Q16.16 engine retains the CPU whole-request win reported above.

## Reproduction and scope

The GPU ran on a GeForce RTX 5090, driver 580.196.07, CUDA 12.8.93, GCC 11.4.0, PyTorch 2.8.0+cu128 and Transformers 4.55.4. The CPU ran on a Ryzen 7 7700, GCC 13.3.0, PyTorch 2.8.0+cpu and the same Transformers version. Whole-request CPU timing pinned eight threads to cores 0–7. Both direct conversions from the pinned BF16 source reproduced the published MGWI and MGW hashes. The Hugging Face card, staging tool and article draft accompany the code. [Reproduction commands](docs/REPRODUCE.md) · [Checkpoint digests](PROVENANCE.md) · [Publication materials](publication/README.md)

These are single-stream, fixed-length, warmed requests with host-visible logits and greedy selection. The PyTorch measurements provide a baseline for this particular runtime. Stronger production floating runtimes, other accelerators, continuous batching, long-context generation and standardized whole-corpus or instruction-following evaluations remain open comparisons.
