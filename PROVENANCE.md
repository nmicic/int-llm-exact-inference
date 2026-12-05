# Source and checkpoint provenance

The repository includes the required C and C++ source. A build does not depend on sibling checkouts. Source headers retain their authorship and license notices.

| Component | Origin | Use |
|---|---|---|
| `vendor/int-llm` | [Integer inference engine at 0b4b6d0](https://github.com/nmicic/int-llm/tree/0b4b6d04eb3e9e969d125804a154309eed3be9de) | Unmodified serial wide forward, model loader, arithmetic, deterministic fingerprint and native exporter |
| `vendor/precision-ladder` | [Precision ladder at 7cc4b94](https://github.com/nmicic/int-llm-precision-ladder/tree/7cc4b9400185b9774a59c3228ab4c8af60ee770b) | MGWI loader, model definitions and BF16-to-MGWI converter |
| BF16 checkpoint and tokenizer | [TinyLlama-1.1B-Chat-v1.0 at 5243d15](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1) | Apache-2.0 base model, identical source for the three representations |
| Quality sample | [WikiText-2 raw test split at b08601e](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | Sampled evaluation from WikiText by Merity et al. and Wikipedia contributors. Our release contains scores, row offsets and logit hashes. The generator reads the dataset from its publisher. |

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| BF16 SafeTensors | 2,200,119,864 | `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933` |
| F11/F12 MGWI | 2,200,116,192 | `fa733f5afdec220a91fbaae17ce00bcc20685f25afadd3eec92cfde0af1192c7` |
| Q16.48 MGW | 8,800,406,496 | `7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8` |
| Layer-zero fixture | 4,329,492 | `30092917eaf52b952b2e23f6f7a893e6da577bd488cf184cfd973a0b732d45f9` |

The upstream arithmetic header hashes to `38520b39b86f5fe90f7d92cd3a3026877e16370f15a85c9b5f22079e291abf6c`. Both the precision-ladder copy and the [Q16.16 project at e31cf46](https://github.com/nmicic/int-llm-q16-16/tree/e31cf46a911076a82f6d51bc577a1cdded4e1b31) hash to `21d6952213c1afcd1ad22e9b7a630cfdc619d10f7497978d00a2a9a0d9d95735`. The comment edits compile to the same preprocessed source under native and portable arithmetic. All six builds produced fingerprint `c0d933ea340452ec`. The verification script builds the two vendored headers by default and the third with `--q16`. The generated CUDA header hashes to `ffc3c4e353990cd87a2536788ebbc44eb52d6a89cb836c06171ee6849a81ad1e`. [Verification script](validation/math_headers.py)

The projection study draws on residue-number arithmetic and signed reconstruction. Mazumder, Calotoiu and Hoefler analyze Ozaki scheme II and the choice of low-precision matrix products for emulating FP64. Our target is a deterministic fixed-point transformer. The paper's FP64 speedups and our inference timings describe different operations and baselines. [Paper](https://arxiv.org/abs/2609.37693)

Digit splitting is the older route. The Ozaki scheme divides both operands into slices whose products are exact at a lower precision, and Ootomo, Ozaki and Yokota ran it on integer Tensor Cores to emulate FP64 products. The byte limbs here are the fixed-point case: the slices are the bytes of the stored integers, so no rounding step is involved. [DGEMM on Integer Matrix Multiplication Unit](https://arxiv.org/abs/2306.11975)

My Cunningham CPU v34 sieve uses `crt_combine` to build candidate starting values from admissible residue classes. I used the same recurrence in the initial TinyLlama projection experiment, with prefix products and modular inverses precomputed for all rows. The CUDA projection kernel merges the modular dot products and restores the signed result. [CPU sieve](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cpu/cc_gmp_v34_bit-vector_10.c#L916) · [CRT merge](src/spike.hpp#L46) · [TinyLlama CUDA reconstruction](src/gpu.cu#L30)

In the Cunningham CUDA v15 program, `generate_bases` scans residues modulo 5 × 7 × 11 × 13 × 17 × 19 on the host. The GPU filter checks wheel positions against precomputed residue masks. Its reported search rate estimates candidate positions screened from completed tiles and the average number of wheel positions per tile, divided by elapsed session time. [Host base generation](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cuda/cc18_filter_cuda_CpC_v15.cu#L1017) · [GPU sieve](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cuda/cc18_filter_cuda_CpC_v15.cu#L1753) · [Throughput calculation](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cuda/cc18_filter_cuda_CpC_v15.cu#L4272)

The lossless row-grid experiment uses the Apache-2.0 digit kernels in `experiments/wide-digits`. The same checked-in `narrow.h` supplies CPU weight repacking, the VNNI dot primitive and its portable scalar counterpart. Its SHA-256 is `3c89a427a0a187accc64e1f5baf4e0952d003b2e5c1e29eb73e5d2f89902cdca`. The batched CPU transformer and its token-major control both call these primitives. The stacked wide GPU prefill uses its own row-grid planner, digit GEMM and sparse-correction kernel. [CPU integration](inference/wide_cpu.inc) · [Wide CUDA implementation](inference/width.cuh)
