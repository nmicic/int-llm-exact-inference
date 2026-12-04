# TinyLlama exact integer inference · validation report

On the measured RTX 5090 and Ryzen 7 7700, fixed-point TinyLlama beat the native PyTorch BF16 control for both tested request shapes. The largest gains came on the decode-heavy 64+32 request. The integer engine reproduces the specified fixed-point model exactly. Evaluating that model against BF16 on held-out text found 18 different top choices among 768 predictions.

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

The earlier optimization sweep reported 53.91 vs 93.37 ms on the GPU and 932.03 vs 1,830.81 ms on the CPU for 64+32. Its 256+8 cached GPU result was 25.02 vs 31.47 ms. Those files include configurations that lost, including the initial CRT path, individual switches, streamed residues, reference CPU, and plain int16 rows. The timing comparisons above are a new run of the same experiment. Saved reports that cite the same measurements count as one source of timings. [Original GPU ablations](results/gpu-fast.json) · [Original CPU controls](results/cpu-fast.json)

## Numerical identity and prediction quality

The numerical oracle runs token-major C++ and accumulates projection products in signed 128-bit integers. We compared the SHA-256 of every complete logit file from that reference, the packed CPU engine, cached GPU limbs and streamed GPU limbs. The 64 distinct prompts range from 1 to 256 tokens. Thirty-two follow original WikiText continuations for 24 prediction positions each. Thirty-two synthetic sequences exercise greedy decode, unusual token IDs, and lengths on either side of the dispatch threshold. All four implementations agree on all **880 × 32,000 = 28,160,000** signed logits per implementation. A separate test checks forced-token alignment by recomputing each prefix from scratch. [Per-case digests](results/exactness) · [Verifier](evaluation/verify.py) · [Teacher-forcing check](validation/teacher.py)

For quality we used the same 32 WikiText-2 raw test windows and tokenizer in both models. Native PyTorch BF16 scored the full causal sequences in SDPA. Each fixed-point prediction consumed precisely the same history through its KV cache. Scores use natural logs and the original next-token labels.

| Metric on 768 labels | PyTorch BF16 | Q16.16 integer |
|---|---:|---:|
| Mean negative log-likelihood, nats/token | 2.85090 | 2.85225 |
| Sample perplexity | 17.3033 | 17.3267 |
| Correct next-token top choices | 323 / 768 | 323 / 768 |

The two models chose the same top token **750/768 (97.66%)**. Mean KL(BF16 ∥ integer) was 0.000600 nats/token. The paired change in NLL was +0.00135 nats/token, with a 95% window-resampled bootstrap interval of −0.00205 to +0.00495. The small test suggests close behavior on these windows. It leaves broad language quality and chat behavior open. The comparison includes weight rounding, reduced-state precision and fixed-point operations together. [Per-window scores and method](results/quality.json) · [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

## What executed

The release GPU trace on 64+32 contains 33 graph replays per engine. Integer prefill launched **154 CUTLASS signed-INT8 Tensor Core GEMMs**, 154 limb recombinations and a direct integer vocabulary head. The 32 decode steps used 4,960 direct packed-row projection kernels, or 155 per step. The BF16 control launched 154 BF16 Tensor Core GEMMs in prefill and BF16 matrix-vector kernels in decode. Both paths copied all 33 logit vectors back across the device boundary for greedy feedback. Integer values are widened to the common file format on the host. The trace is an execution check. All headline times came from unprofiled runs. [Release dispatch counts](results/narrow-dispatch.json) · [Earlier residue dispatch](results/width-dispatch.json)

The Ryzen executes the full transformer locally. The fast projection path uses AVX-512 VNNI with checked partial-sum limits. Packing by row cuts weight traffic during decode. In the native CPU kernel tests, 2,128 projections and 494,600 outputs matched their signed-128 controls. The portable scalar edge build also passed on Apple silicon. The CUDA edge run matched all 360 byte-limb dot cases, 170 word-row cases, and the norm, attention and table output checks. [CPU and GPU gates](validation) · [Arithmetic provenance](docs/PROVENANCE.md)

## Wide arithmetic and the alternatives

We also rebuilt the original eight-byte Q16.48 MGW. Every tested wide GPU backend matched the CPU oracle's nine full logit vectors on each of the two prompts. The table gives pooled medians of fourteen requests per integer cell, seven in each order. The BF16 control has seven measurements with reused graph I/O. [64+8 samples](results/wide-rerun.json) · [6+8 samples](results/wide-short.json) · [BF16 samples](results/wide-bf16.json)

| GPU request | All-direct wide | Compact direct | Pure CRT | Mixed CRT/direct | PyTorch BF16 |
|---|---:|---:|---:|---:|---:|
| 64+8 | 112.04 ms | 89.18 ms | 100.64 ms | **41.02 ms** | 26.41 ms |
| 6+8 | 63.28 ms | **37.65 ms** | 96.84 ms | 37.67 ms | 25.29 ms |

At 64+8, mixed CRT/direct is **2.73×** faster than the wide all-direct implementation and **2.17×** faster than compact direct. At six prompt tokens, mixed selects compact direct throughout. CPU full-model CRT also lost to threaded wide direct in the original run. The CRT method's strongest full-request result is specific to long enough prefills in the wide integer model. [Width study](inference/WIDTH.md)

An additional wide representation exploits the short significands of the BF16-derived weights. It stores a narrow main plane and exact sparse corrections. Our fresh 155-matrix projection sweep compared 3,409,920 outputs from four optimized implementations with the serial exact kernel, and also checked 40 serial cases against the host oracle. All agreed. The best observed sweep times were 5.70 ms for split-K int64, 4.65 ms for exact INT8 digit GEMM, 2.19 ms for a direct narrow row kernel and 2.21 ms for one FP16 cuBLAS layout. These are **best-of-five projection sweeps**, with tuned launch shapes and no attention or token feedback. The small direct/FP16 difference is within the range where repeated sweeps matter. CRT is one practical wide arithmetic method. The wide digit kernel is a tested alternative. [Sweep output](results/wide-digit-sweep.txt) · [Kernel source](experiments/wide-digits)

## Reproduction and scope

The GPU ran on a GeForce RTX 5090, driver 580.196.07, CUDA 12.8.93, GCC 11.4.0, PyTorch 2.8.0+cu128 and Transformers 4.55.4. The CPU ran on a Ryzen 7 7700, GCC 13.3.0, PyTorch 2.8.0+cpu and the same Transformers version. CPU timing pinned eight threads to cores 0–7. Both direct conversions from the pinned BF16 source reproduced the published MGWI and MGW hashes. The Hugging Face card, staging tool and article draft accompany the code. [Reproduction commands](docs/REPRODUCE.md) · [Checkpoint digests](docs/PROVENANCE.md) · [Publication materials](publication/README.md)

These are single-stream, fixed-length, warmed requests with host-visible logits and greedy selection. The PyTorch measurements provide a baseline for this particular runtime. Stronger production floating runtimes, other accelerators, continuous batching, long-context generation and standardized whole-corpus or instruction-following evaluations remain open comparisons.
