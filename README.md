# Exact integer inference for TinyLlama

A two-byte fixed-point checkpoint ran a 64-token prompt plus 32 decode steps in **53.89 ms on an RTX 5090** and **933.71 ms on a Ryzen 7 7700**. PyTorch BF16 took 93.30 ms and 1,818.47 ms on the same machines. That is **1.73×** and **1.95×** for these warmed, single-sequence requests. The GPU control uses CUDA graphs and reused pinned I/O. The CPU control uses eight threads and PyTorch SDPA. [Full report](REPORT.md)

**Exactness** means reproducing the integer model's signed-128 reference logits bit for bit. Across 64 prompts, the optimized CPU and both GPU configurations matched all 28,160,000 reference logits per engine. **Model quality** is a separate comparison. On 768 teacher-forced WikiText-2 test tokens, integer and native BF16 agreed on 750 top choices (97.66%). Sample perplexity was 17.327 for integer and 17.303 for BF16. [Per-window quality scores](results/quality.json) · [Per-engine hashes](results/exactness)

| Machine and request | Fast integer | PyTorch BF16 | BF16 time / integer time |
|---|---:|---:|---:|
| RTX 5090, 64+32, cached | 53.89 ms | 93.30 ms | 1.73× |
| RTX 5090, 64+32, streamed | 56.50 ms | 93.30 ms | 1.65× |
| RTX 5090, 256+8, cached | 25.04 ms | 31.53 ms | 1.26× |
| Ryzen 7 7700, 64+32 | 933.71 ms | 1,818.47 ms | 1.95× |
| Ryzen 7 7700, 256+8 | 722.32 ms | 761.18 ms | 1.05× |

Each cell is the median of ten whole requests over two opposing run orders. “64+32” means 64 prompt tokens and 32 KV-cached decode steps after the prefill prediction. Checkpoint loading, graph capture and warmups precede measurement. The GPU's setup memory delta for 64+32 was 3.71 GB cached, 1.79 GB streamed and 2.54 GB for PyTorch BF16. These numbers include resident allocations beyond the weights. [GPU samples](results/narrow-gpu.json) · [CPU samples](results/narrow-cpu.json)

## Where CRT helps

For the two-byte checkpoint, the fastest tested GPU prefill splits each weight into two signed bytes and each activation into four. One stacked INT8 Tensor Core GEMM computes eight partial products. Exact integer recombination recovers the dot product. Decode uses direct CUDA integer kernels. The CPU path uses packed rows and AVX-512 VNNI. None of these fast paths requires CRT.

For the original eight-byte Q16.48 checkpoint, CRT prefill with direct decode reduced a 64+8 GPU request from **112.0 ms to 41.0 ms**, with the same wide reference logits. A separate lossless digit experiment can also run wide projections on INT8 Tensor Cores. Its projection-only timings and the complete request study are reported separately. [CRT, byte limbs and losing variants](inference/WIDTH.md)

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

The model is derived from TinyLlama-1.1B-Chat-v1.0. The evidence covers one model, one CPU, one GPU and the listed request shapes. The repository includes the custom runtime, conversion tools, publication materials and Apache-2.0 code. [Source revisions and artifact hashes](docs/PROVENANCE.md) · [Base model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · [License](LICENSE)
