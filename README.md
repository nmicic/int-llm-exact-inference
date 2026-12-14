# Exact fixed-point inference for language models (int-llm-exact-inference)

**Author:** Nenad Micic, Belgium — [LinkedIn](https://be.linkedin.com/in/nenadmicic)
· [ORCID 0009-0005-6816-8621](https://orcid.org/0009-0005-6816-8621)

Copyright (c) 2026 Nenad Mićić — Apache-2.0

Given the same integer checkpoint and tokens, this runtime produces identical next-token scores (logits) on a CPU and a GPU. Comparing every score lets you catch a numerical regression even when the generated text looks right.

**This release ships the TinyLlama-1.1B-Chat runner.** For a 64-token prompt followed by 32 decode steps, PyTorch BF16 took **1.73× as long on an RTX 5090** and **1.95× as long on a Ryzen 7 7700**. Experimental ports of SmolLM2, LLM-jp, Qwen2.5 (0.5B and 7B), Qwen3, OLMo and Phi-3 Mini bring the total to **11 checkpoints across five architectures**. All eleven matched their integer reference on both devices. Integer was faster at generating tokens after a 64-token prompt. PyTorch BF16 processed long prompts faster on the GPU.

[Benchmark tables](#where-the-speedup-holds) · [Validation report](RESULTS.md) · [Interactive INT8 and CRT example](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0) · [How to cite](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017343)

## Where the speedup holds

We timed each request ten times after warmup, one sequence at a time. The tables show the median time for the whole request. The **shorter time** is bold. Processing the prompt (prefill) gives the first prediction. Each decode step gives one more. The integer GPU engine splits its weights into bytes before timing. Both CPU engines use eight threads.

| Model on RTX 5090 GPU | Prompt tokens | Decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|---:|---:|
| TinyLlama-1.1B | 64 | 32 | **53.89** | 93.30 |
| TinyLlama-1.1B | 256 | 8 | **25.04** | 31.53 |
| Qwen2.5-7B | 64 | 32 | **253.34** | 364.97 |
| Qwen2.5-7B | 256 | 8 | 117.95 | **113.05** |

| Model on Ryzen 7 7700 CPU | Prompt tokens | Decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|---:|---:|
| TinyLlama-1.1B | 64 | 32 | **933.71** | 1,818.47 |
| TinyLlama-1.1B | 256 | 8 | **722.32** | 761.18 |
| Qwen2.5-7B | 64 | 32 | **6,291.67** | 10,025.43 |
| Qwen2.5-7B | 256 | 8 | 5,264.95 | **4,130.87** |

With 64 prompt tokens and 32 decode steps, integer finished faster on all 11 checkpoints on both devices. With 256 prompt tokens and 8 decode steps, integer finished faster on **8 of 11** on the GPU and **5 of 11** on the CPU.

On the 5090, PyTorch processed 256-, 1,024- and 2,047-token prompts faster on **every checkpoint**. Integer generated the next token after 2,047 prompt tokens **1.08–1.60× faster**. At that length on the Ryzen, integer processed the prompt faster on four models and generated the next token faster on ten.

The floating runtime also matters. At 64+32, integer Qwen2.5-7B beat llama.cpp with BF16 weights on both machines. On SmolLM2-135M the two GPU times were nearly identical at 34.49 ms for integer and 34.36 ms for llama.cpp. [Per-model times, floating controls and context limits](docs/MODEL_SUPPORT.md)

![TinyLlama median request time in milliseconds for integer and PyTorch BF16 on the RTX 5090 and Ryzen 7 7700. Integer finished sooner on both devices for both requests.](publication/request-latency.png)

*TinyLlama request times. The chart labels 64+32 and 256+8 give prompt tokens followed by decode steps. The GPU and CPU panels use different time scales.*

## How the integer runtime works

The converter rounds TinyLlama’s weights to 16-bit integers. The checkpoint occupies 2.20 GB, about the same as BF16, and activations have 16 fractional bits in a 32-bit integer (Q16.16). The CPU reads bit-packed weight rows. For GPU prefill, CUDA splits integers into signed bytes (*byte limbs*), multiplies them on INT8 Tensor Cores, accumulates in INT32 and recombines the partial sums exactly. Both devices use direct integer kernels for decode. Building GPU byte planes on demand cut TinyLlama’s setup memory from 3.71 GB to 1.79 GB and raised 64+32 latency to 56.50 ms. Even Qwen2.5-7B fit on the 32 GiB 5090 at 64+32, using 10.55 GiB streamed or 22.72 GiB cached. [Kernel details](inference/FAST.md) · [TinyLlama measurements](RESULTS.md) · [7B memory](docs/MODEL_SUPPORT.md#prompt-length-and-floating-runtime)

In my Cunningham chain search I used the Chinese remainder theorem (CRT) to combine residues. I tried the same idea for dot products here. Byte limbs gave the shorter TinyLlama prefill in **10 of 12 comparisons**. CRT won the two 256-token cases with Q16.48 state and cached residues, saving 8–9% of prefill time while using 3.0–3.4× as much device memory at setup. [Cunningham chain search](https://github.com/nmicic/cunningham-chain-search) · [All twelve comparisons](inference/WIDTH.md)

**Try one dot product.** Three remainders narrow 2,101,401 possible integers to a single answer, **480,000**. Add the channels one at a time, change the inputs, or open `viz/index.html` offline. [Interactive example](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0) · [Worked example](docs/int8-crt.md) · [PDF](docs/int8-crt.pdf)

## Exact logits and prediction quality

On 64 TinyLlama prompts, the packed CPU engine and both CUDA layouts each matched **28,160,000 logits bit for bit** against a reference that accumulates each projection dot product in signed 128-bit arithmetic. To compare with the original floating-point model, we scored next-token predictions. On 768 WikiText-2 targets, integer and GPU BF16 chose the same token 750 times. Sample perplexity was 17.327 for integer and 17.303 for BF16. Across all eleven checkpoints, the integer top choice differed from FP32 on 2–23 of 768 targets per model, fewer on each sample than GPU BF16 (12–35). [TinyLlama digests](results/exactness) · [TinyLlama scores](results/quality.json) · [Per-model scores](docs/MODEL_SUPPORT.md#next-token-choices-compared-with-fp32)

The 768-token quality sample used contexts of 8 to 119 tokens. Across 64 longer WikiText-2 windows, each with 511 next-token predictions, mean KL divergence from FP32 was 0.001250 for v0.1.0 and 0.000330 for PyTorch BF16. The v0.1.0 attention calculation rounds down each weighted value before adding. Rounding down once after summing reduced KL to 0.000309 on the same windows. This changes the logits and is planned for the next version.

## Run TinyLlama

Check the stored release evidence offline with `python3 evaluation/verify.py`. To generate text on a Linux CPU, use GCC with OpenMP and allow space for the 2.20 GB source and its converted checkpoint.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy tokenizers==0.21.4
python tools/checkpoint.py fetch models/bf16
python tools/checkpoint.py pack models/bf16 models/tinyllama.mgwi
make build/width-fast
OMP_NUM_THREADS=8 python tools/generate.py models/tinyllama.mgwi models/bf16/tokenizer.json 'The capital of France is'
```

On an RTX 5090, build with `make build/width-gpu CUDA_ARCH=sm_120` and add `--engine cuda` or `--engine cuda-stream` to the generation command.

The CI workflow builds the CPU engines and checks the recorded results. [Numerical checks on GitHub](https://github.com/nmicic/int-llm-exact-inference/actions/workflows/check.yml)

## Reading guide

| What you will find | Document |
|---|---|
| Decode accounts for about 93% of TinyLlama’s cached 64+32 GPU request. Includes phase times, memory, quality and kernel traces. | [Release results](RESULTS.md) |
| Times for every checkpoint, the llama.cpp controls, context limits and architecture changes | [Model support](docs/MODEL_SUPPORT.md) |
| Commands to rebuild the checkpoint, generate reference logits and time both devices | [Reproduction guide](docs/REPRODUCE.md) |
| How packed CPU rows and CUDA kernels preserve the reference arithmetic | [Fast inference paths](inference/FAST.md) |
| When CRT or byte limbs win, including the original eight-byte weights | [Arithmetic widths](inference/WIDTH.md) |
| Pinned sources, checkpoint hashes and prior work on digit splitting and CRT | [Provenance](PROVENANCE.md) |
| Release citation, author ORCID and a separate citation for the 11-checkpoint comparison | [Citation guide](citation.md) |
| Where to find the raw TinyLlama timing samples, quality scores and digests | [Measurement files](results/README.md) |
| Three fresh-build sessions reproduced the 64+32 result on both devices. Includes alternate prompts and how to pool the samples. | [Repeat measurements](results/repeatability/README.md) |
| How Euler’s identity and Cunningham chains led to exact INT8 dot products, with runnable Python and C examples | [INT8 and CRT](docs/int8-crt.md) · [PDF](docs/int8-crt.pdf) · [Offline visualization](viz/index.html) |
| How prefill and decode shaped the TinyLlama and Qwen results | [Timing article on Hugging Face](https://huggingface.co/blog/nmicic/int-llm-exact-inference) |
| The two-byte checkpoint, intended use and measured limits | [TinyLlama MGWI on Hugging Face](https://huggingface.co/nmicic/TinyLlama-1.1B-Chat-v1.0-MGWI) |
| How to stage the checkpoint, model card, license and checksums for the Hub | [Publication guide](publication/README.md) |

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

[Apache License 2.0](LICENSE) · [Third-party notices](NOTICE)
