# Exact fixed-point inference for language models

The first validated checkpoint is **TinyLlama-1.1B-Chat-v1.0**. All inference timings and quality measurements below apply to this checkpoint. [Model support and porting notes](docs/MODEL_SUPPORT.md)

A two-byte fixed-point checkpoint ran a 64-token prompt plus 32 decode steps in **53.89 ms on an RTX 5090** and **933.71 ms on a Ryzen 7 7700**. PyTorch BF16 took 93.30 ms and 1,818.47 ms on the same machines. That is **1.73×** and **1.95×** for these warmed, single-sequence requests. The GPU control uses CUDA graphs and reused pinned I/O. The CPU control uses eight threads and PyTorch SDPA. [Full report](RESULTS.md)

**Exactness** means reproducing the integer model's signed-128 reference logits bit for bit. Across 64 prompts, the optimized CPU and both GPU configurations matched all 28,160,000 reference logits per engine. **Model quality** is a separate comparison. On 768 teacher-forced WikiText-2 test tokens, integer and PyTorch BF16 on the RTX 5090 agreed on 750 top choices (97.66%). Sample perplexity was 17.327 for integer and 17.303 for BF16. Against an FP32 evaluation of the original checkpoint, the integer model differed on 8 top choices and BF16 runs on 8 to 13. [Per-window quality scores](results/quality.json) · [FP32 and BF16 comparison](results/float-agreement.json) · [Per-engine hashes](results/exactness)

| Machine and request | Fast integer | PyTorch BF16 | BF16 time / integer time |
|---|---:|---:|---:|
| RTX 5090, 64+32, cached | 53.89 ms | 93.30 ms | 1.73× |
| RTX 5090, 64+32, streamed | 56.50 ms | 93.30 ms | 1.65× |
| RTX 5090, 256+8, cached | 25.04 ms | 31.53 ms | 1.26× |
| Ryzen 7 7700, 64+32 | 933.71 ms | 1,818.47 ms | 1.95× |
| Ryzen 7 7700, 256+8 | 722.32 ms | 761.18 ms | 1.05× |

Each cell is the median of ten whole requests over two opposing run orders. “64+32” means 64 prompt tokens and 32 KV-cached decode steps after the prefill prediction. Checkpoint loading, graph capture and warmups precede measurement. The GPU's setup memory delta for 64+32 was 3.71 GB cached, 1.79 GB streamed and 2.54 GB for PyTorch BF16. These numbers include resident allocations beyond the weights. [GPU samples](results/narrow-gpu.json) · [CPU samples](results/narrow-cpu.json)

## Byte limbs and CRT

In my Cunningham chain search, the CPU sieve uses the Chinese remainder theorem (CRT) to combine allowed residues one prime at a time and find candidate chain starts. I adapted that incremental merge to reconstruct signed dot products from their residues in the TinyLlama projection experiment. [Cunningham chain search](https://github.com/nmicic/cunningham-chain-search) · [CPU sieve](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cpu/cc_gmp_v34_bit-vector_10.c#L916) · [TinyLlama reconstruction](src/spike.hpp#L46)

My CUDA v15 chain search enumerates the allowed bases on the host and screens candidates on the GPU. In runs targeting first-kind chains of 19 primes on an RTX 5090, the search reported about 100 billion candidate starts per second (96–98 billion/s sustained). [CUDA filter](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cuda/cc18_filter_cuda_CpC_v15.cu#L1753) · [Cunningham search benchmark](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cuda/README.md#L34)

On the RTX 5090, **byte limbs gave the shorter prefill in 10 of 12 comparisons**. We varied the activation and weight formats, prompt length (64 or 256 tokens), and whether weight planes were cached or generated on demand. All integer configurations matched a fresh CPU oracle for their format. The two CRT wins were **256-token prefills with Q16.48 state and cached planes**. CRT saved 8–9% prefill time there and used about 3.0–3.4× as much device memory after setup. [All twelve comparisons](inference/WIDTH.md) · [Paired samples](results/prefill-methods.json)

With the original eight-byte Q16.48 weights and 64 prompt tokens, cached byte limbs took **7.96 ms** in prefill versus **11.72 ms** for cached CRT. For the entire 64+8 request the times were **37.24 ms for integer limbs**, **40.98 ms for integer CRT** and **26.49 ms for PyTorch BF16**. Decoding the two-byte checkpoint in the headline uses direct integer kernels on both devices.

The original Q16.48 weights also admit a lossless row representation. On the Ryzen its integrated VNNI runner took **47.08 ms per decode step**, ahead of PyTorch BF16 at 53.66 ms. Batched prefill cut 64-token processing from 2.783 s to 0.809 s. The complete wide 64+32 request still took **2.315 s** against **1.815 s** for BF16. A separate GPU projection sweep timed all 155 linear maps at **2.19 ms** for the exact row kernel and **2.21 ms** for the tested FP16 cuBLAS kernel. End-to-end timings include additional transformer work and token feedback. [Wide CPU and GPU results](RESULTS.md)

## Run it

On a Linux CPU with GCC and OpenMP, use the pinned BF16 source to make the two-byte MGWI. The conversion requires NumPy and enough disk space for both checkpoints. To use a supplied MGWI, place it in `models/` and use the pinned base tokenizer.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy tokenizers==0.21.4
python tools/checkpoint.py fetch models/bf16
python tools/checkpoint.py pack models/bf16 models/tinyllama.mgwi
make build/width-fast
OMP_NUM_THREADS=8 python tools/generate.py models/tinyllama.mgwi models/bf16/tokenizer.json 'The capital of France is'
```

For the RTX 5090, build `make build/width-gpu CUDA_ARCH=sm_120` and add `--engine cuda` or `--engine cuda-stream` to the generation command. To verify the stored exactness and quality evidence offline, run `python3 evaluation/verify.py`. [Build, timing and evaluation commands](docs/REPRODUCE.md) · [Fast kernels](inference/FAST.md)

Continuous integration builds the Linux CPU engines, exercises checkpoint directory handling and arithmetic edge cases, and checks the recorded evidence. The packed CPU test reports which instruction paths the runner can execute. Full-model and CUDA runs use the hardware procedure in the reproduction guide. [CI workflow](.github/workflows/check.yml)

The model is derived from TinyLlama-1.1B-Chat-v1.0. The evidence covers one model, one CPU, one GPU and the listed request shapes. The repository includes the custom runtime, conversion tools, publication materials and Apache-2.0 code. [Source revisions and artifact hashes](PROVENANCE.md) · [Base model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · [License](LICENSE)

## Related int-llm repositories

Three related projects provide the inference engine, checkpoint format and fixed-point arithmetic used in `int-llm-exact-inference`.

- [`int-llm`](https://github.com/nmicic/int-llm) is the Q16.48 integer engine in C. Its serial forward is the reference for the original wide weights.
- [`int-llm-precision-ladder`](https://github.com/nmicic/int-llm-precision-ladder) introduced the two-byte F11/F12 weights. Its loader and converter are vendored here.
- [`int-llm-q16-16`](https://github.com/nmicic/int-llm-q16-16) trains with Q16.16 state and shares the arithmetic header.
