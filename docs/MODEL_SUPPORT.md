# Model support and cross-model results

**The v0.1.0 converter and generation command run TinyLlama-1.1B-Chat-v1.0.** The ten other checkpoints below ran in experimental ports. The release includes the TinyLlama runtime, raw evidence and reproduction commands. The tables here summarize the follow-up measurements. [Run TinyLlama](../README.md#run-tinyllama) · [TinyLlama results](../RESULTS.md) · [Checkpoint revision and hashes](../PROVENANCE.md)

## Results by checkpoint

Each table compares total request time on one device. The **shorter time** in each row is bold.

### RTX 5090 GPU

| Model on RTX 5090 GPU<br>64 prompt tokens, 32 decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|
| TinyLlama-1.1B-Chat-v1.0 | **53.89** | 93.30 |
| SmolLM2-135M-Instruct | **34.49** | 68.58 |
| LLM-jp-3-150m | **17.11** | 31.46 |
| SmolLM2-360M-Instruct | **45.66** | 94.10 |
| LLM-jp-3-440m | **28.26** | 51.45 |
| Qwen2.5-0.5B-Instruct | **44.45** | 81.20 |
| Qwen3-0.6B | **55.29** | 108.72 |
| OLMo-1B-hf | **51.32** | 85.06 |
| SmolLM2-1.7B-Instruct | **96.82** | 124.89 |
| Phi-3-mini-4k-instruct | **189.50** | 221.63 |
| Qwen2.5-7B-Instruct | **253.34** | 364.97 |

| Model on RTX 5090 GPU<br>256 prompt tokens, 8 decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|
| TinyLlama-1.1B-Chat-v1.0 | **25.04** | 31.53 |
| SmolLM2-135M-Instruct | **13.09** | 22.37 |
| LLM-jp-3-150m | **6.10** | 10.02 |
| SmolLM2-360M-Instruct | **18.32** | 29.64 |
| LLM-jp-3-440m | **11.40** | 17.04 |
| Qwen2.5-0.5B-Instruct | **17.62** | 25.36 |
| Qwen3-0.6B | **23.60** | 35.32 |
| OLMo-1B-hf | **24.13** | 28.01 |
| SmolLM2-1.7B-Instruct | 41.08 | **40.58** |
| Phi-3-mini-4k-instruct | 85.98 | **71.79** |
| Qwen2.5-7B-Instruct | 117.95 | **113.05** |

### Ryzen 7 7700 CPU

| Model on Ryzen 7 7700 CPU<br>64 prompt tokens, 32 decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|
| TinyLlama-1.1B-Chat-v1.0 | **933.71** | 1,818.47 |
| SmolLM2-135M-Instruct | **173.17** | 521.58 |
| LLM-jp-3-150m | **83.32** | 244.28 |
| SmolLM2-360M-Instruct | **445.24** | 863.13 |
| LLM-jp-3-440m | **381.49** | 659.35 |
| Qwen2.5-0.5B-Instruct | **449.27** | 987.49 |
| Qwen3-0.6B | **715.58** | 1,245.79 |
| OLMo-1B-hf | **1,034.48** | 1,878.42 |
| SmolLM2-1.7B-Instruct | **1,881.71** | 2,780.23 |
| Phi-3-mini-4k-instruct | **3,806.82** | 5,528.66 |
| Qwen2.5-7B-Instruct | **6,291.67** | 10,025.43 |

| Model on Ryzen 7 7700 CPU<br>256 prompt tokens, 8 decode steps | Integer time (ms) | PyTorch BF16 time (ms) |
|---|---:|---:|
| TinyLlama-1.1B-Chat-v1.0 | **722.32** | 761.18 |
| SmolLM2-135M-Instruct | **125.63** | 221.52 |
| LLM-jp-3-150m | **59.35** | 86.90 |
| SmolLM2-360M-Instruct | **306.63** | 398.08 |
| LLM-jp-3-440m | 392.60 | **247.95** |
| Qwen2.5-0.5B-Instruct | **307.46** | 371.91 |
| Qwen3-0.6B | 934.22 | **533.00** |
| OLMo-1B-hf | 1,096.02 | **779.10** |
| SmolLM2-1.7B-Instruct | 1,286.48 | **1,141.76** |
| Phi-3-mini-4k-instruct | 3,604.90 | **2,292.97** |
| Qwen2.5-7B-Instruct | 5,264.95 | **4,130.87** |

### How we timed each request

Each time is the median of ten warm requests across two rounds, one sequence at a time. We add prompt processing and decode time for each request before taking the median. Both engines start with the same prompt, return all next-token scores to the host and use their own highest-scoring token for the next step. Timing starts after checkpoint loading, warmup and CUDA graph capture. The integer GPU engine caches the weight planes. The integer CPU engine uses packed weights. Both CPU engines use eight threads. [TinyLlama GPU samples](../results/narrow-gpu.json) · [TinyLlama CPU samples](../results/narrow-cpu.json)

The comparison spans five architectures. TinyLlama, SmolLM2 and LLM-jp use Llama-style attention and feed-forward layers. The other four are Qwen2.5, Qwen3, OLMo and Phi-3. PyTorch casts OLMo’s FP32 source weights to BF16 for the floating control. Qwen2.5-7B uses the integer profile that scales the attention dot product before clipping it to the range of the state.

### Prompt length and floating runtime

At 2,047 prompt tokens, PyTorch BF16 processed the prompt faster on the 5090 for all eleven models. Integer produced the following token faster on all eleven. On the Ryzen, integer processed the prompt faster for four models (SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B and TinyLlama) and produced the next token faster for ten. LLM-jp-3-440m was the exception at 45.16 ms for the integer decode step and 32.15 ms for BF16. Each of these long-prompt medians covers five warm requests.

A second floating control used llama.cpp with BF16 matrix weights and an FP16 key/value cache. On Qwen2.5-7B, 64+32 took 317.73 ms on the 5090 and 9,041.33 ms on the Ryzen, versus 253.34 and 6,291.67 ms for integer. At 256+8, llama.cpp finished sooner on both devices at 99.68 and 5,056.52 ms. On SmolLM2-135M at 64+32 the fastest repeatable llama.cpp GPU setting took 34.36 ms, close to the integer engine’s 34.49 ms. The corresponding PyTorch time was 68.58 ms.

Qwen2.5-7B fit on the 32 GiB 5090. At 64+32, device memory used across setup rose by 22.72 GiB with cached planes, 10.55 GiB with streamed planes and 14.43 GiB with PyTorch BF16. Both integer layouts keep weights on the GPU. Streaming constructs the prefill byte planes on demand.

## Exactness, quality and context

Each checkpoint had its own signed-128 projection reference. The packed CPU engine and both CUDA layouts matched it on 32 teacher-forced WikiText-2 windows and 32 synthetic greedy prompts, covering 880 full-vocabulary vectors per checkpoint. For SmolLM2-135M, an Apple M3 also reproduced the complete suite at one, two and eight threads.

### Next-token choices compared with FP32

We scored each checkpoint on 768 English WikiText-2 targets. A mismatch means the engine chose a different next token from the original checkpoint running in FP32. Fewer mismatches mean closer agreement.

| Model | Integer<br>Next-token mismatches with FP32 (out of 768) | PyTorch BF16 on RTX 5090<br>Next-token mismatches with FP32 (out of 768) |
|---|---:|---:|
| TinyLlama-1.1B-Chat-v1.0 | 8 | 12 |
| SmolLM2-135M-Instruct | 4 | 26 |
| LLM-jp-3-150m | 12 | 25 |
| SmolLM2-360M-Instruct | 2 | 16 |
| LLM-jp-3-440m | 19 | 23 |
| Qwen2.5-0.5B-Instruct | 23 | 28 |
| Qwen3-0.6B | 6 | 13 |
| OLMo-1B-hf | 11 | 20 |
| SmolLM2-1.7B-Instruct | 7 | 18 |
| Phi-3-mini-4k-instruct | 6 | 35 |
| Qwen2.5-7B-Instruct | 12 | 18 |

Qwen2.5-7B illustrates how the arithmetic matters. Scaling the attention score before clipping it reduced top-choice differences from 126 to 12 with the same weights. GPU BF16 differed from FP32 on 18 targets.

### Context limits

Ten measured profiles cap prompt plus decode at 2,048 positions. The Phi-3 Mini port accepts up to 4,096 and matched the integer reference through 2,049 total positions, including a full 2,048-token prefill across its sliding-window boundary. Qwen2.5-7B’s upstream context is 32,768 positions. The port was tested with the 2,048-position limit. [Qwen2.5-7B configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/config.json)

## What it takes to add a model

The released runner checks for TinyLlama’s 22 layers, width 2,048, MLP width 5,632, 32 query heads, four KV heads, head size 64 and vocabulary of 32,000. The generation tool uses TinyLlama’s special token IDs. The converter and evaluation scripts pin its checkpoint and reference files. An initial loader check on the five configurations below stopped at this shape check in every case. The follow-up ports implemented the additional behavior shown here. [Shape check](../inference/model.c) · [Token validation](../inference/bench.cpp) · [Generation](../tools/generate.py) · [Converter](../tools/checkpoint.py)

| Checkpoint | Geometry | What the port had to implement |
|---|---|---|
| SmolLM2-360M-Instruct | 32 layers, width 960, 15 query heads, 5 KV heads, vocabulary 49,152 | Tied output embedding and range-safe rotary tables for base 100,000. [Pinned config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/config.json) |
| Qwen2.5-0.5B-Instruct | 24 layers, width 896, 14 query heads, 2 KV heads, vocabulary 151,936 | Learned Q, K and V biases, a tied output head, norm epsilon 10⁻⁶ and rotary base 1,000,000. [Pinned config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) |
| Qwen3-0.6B | 28 layers, width 1,024, 16 query heads, 8 KV heads, head size 128 | A 2,048-wide query projection and learned RMSNorm on each Q and K head before rotary encoding. [Pinned config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) |
| OLMo-1B-hf | 16 layers, width 2,048, 16 query heads, 16 KV heads, vocabulary 50,304 | Conversion from native FP32 weights, a tied output embedding and centered LayerNorm without learned affine parameters. [Pinned config](https://huggingface.co/allenai/OLMo-1B-hf/blob/aee7752d9c08ee4775e9b0091426d8410e8f6a89/config.json) · [Reference LayerNorm](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/olmo/modeling_olmo.py) |
| Phi-3-mini-4k-instruct | 32 layers, width 3,072, 32 query heads, 32 KV heads, vocabulary 32,064 | Two weight shards, fused QKV and gate/up projections, 96-wide heads and a 2,047-position sliding window. [Pinned config](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/f39ac1d28e925b323eae81227eaba4464caced4e/config.json) · [Tensor index](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/f39ac1d28e925b323eae81227eaba4464caced4e/model.safetensors.index.json) |

The v0.1.0 rotary table builder takes the log of `fp_from_int(rope_theta)`. Signed Q16.48 has 15 positive integer magnitude bits. A compiled probe yielded 10,000 → 10,000 for TinyLlama, 100,000 → −31,072 for SmolLM2 and 1,000,000 → 16,960 for Qwen. Position indices from 32,768 upward also wrap in that conversion, within Qwen3’s declared 40,960-position context. A port needs a range-safe frequency calculation and an independent rotary reference. [Rotary initialization](../vendor/int-llm/llama_int.c#L970) · [Fixed-point conversion](../vendor/int-llm/fp_math.h#L530)

For a new checkpoint, pin the model, tokenizer and conversion recipe, then verify the numerical bounds and each architecture-specific operator. Compare full vocabulary logits with a reference through prefill and cached decode. Measure prediction quality on held-out tokens and time both phases on the same hardware against a named floating runtime. [Release protocol](REPRODUCE.md)
