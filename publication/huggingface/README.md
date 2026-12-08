---
license: apache-2.0
base_model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
base_model_relation: quantized
language:
- en
tags:
- tinyllama
- fixed-point
- integer-inference
- text-generation
---

# TinyLlama-1.1B-Chat with two-byte fixed-point weights

This derivative of TinyLlama-1.1B-Chat-v1.0 stores each parameter as a signed 16-bit integer. The attention and feed-forward projection tensors have 12 fractional bits. Global and normalization tensors have 11. The companion runtime evaluates the model with Q16.16 activations and KV state. MGWI is a custom checkpoint format. Download the file and run it with the companion C++ or CUDA executable. [Source checkpoint](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1) · [Runtime]({{CODE_URL}}) · [Build instructions]({{CODE_FILE_URL}}/docs/REPRODUCE.md)

| File | Bytes | SHA-256 |
|---|---:|---|
| `tinyllama.mgwi` | 2,200,116,192 | `fa733f5afdec220a91fbaae17ce00bcc20685f25afadd3eec92cfde0af1192c7` |

The vocabulary and tokenizer come from the pinned base model. The conversion rounds the existing parameters. It uses no additional training. The original model card describes TinyLlama's training data, intended use and limitations. The base model and this derivative carry the Apache-2.0 license. [Base model card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)

## Use

From the companion code checkout, place the downloaded MGWI at `models/tinyllama.mgwi` and install the tokenizer. This example uses the CPU and raw text.

```sh
make build/width-fast
python -m pip install tokenizers==0.21.4
mkdir -p models
curl -fL 'https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1/tokenizer.json' -o models/tokenizer.json
OMP_NUM_THREADS=8 python tools/generate.py models/tinyllama.mgwi models/tokenizer.json 'The capital of France is' --engine cpu
```

On an RTX 5090, build `make build/width-gpu CUDA_ARCH=sm_120` and select `--engine cuda` or `--engine cuda-stream`. The latter builds weight planes on demand. The program accepts a single raw text prefix, adds BOS, and prints its greedy continuation.

## Predictions and timing

On 32 sampled WikiText-2 test continuations (768 teacher-forced tokens), the fixed-point model and PyTorch BF16 on the RTX 5090 chose the same top token 750 times (97.66%). Their sample perplexities were 17.327 and 17.303 respectively. Both predicted the observed next token 323 times. On the same labels, the fixed-point model differed from FP32 on 8 top choices. BF16 differed from FP32 on 8 to 13, depending on the device. These short English windows measure teacher-forced next-token behavior. On a separate numerical comparison covering these 32 windows and 32 synthetic prompts, the optimized integer engines reproduced the signed-128 reference's 28,160,000 fixed-point logits per engine. [Dataset](https://huggingface.co/datasets/Salesforce/wikitext) · [Pairwise quality scores]({{CODE_FILE_URL}}/results/float-agreement.json)

The 768-token quality sample used contexts of 8 to 119 tokens. Across 64 longer WikiText-2 windows, each with 511 next-token predictions, mean KL divergence from FP32 was 0.001250 for v0.1.0 and 0.000330 for PyTorch BF16. The v0.1.0 attention calculation rounds down each weighted value before adding. Rounding down once after summing reduced KL to 0.000309 on the same windows. This changes the logits and is planned for the next version.

For a resident 64-token prompt plus 32 cached decode steps, the RTX 5090 release runs measured 53.89 ms with cached byte planes or 56.50 ms with streamed planes. The PyTorch 2.8 BF16 CUDA graph control took 93.30 ms. The eight-thread Ryzen 7 7700 measured 0.934 s for packed integer and 1.818 s for PyTorch BF16. These medians pool ten requests per engine and shape over two opposing run orders. The repository includes the paired samples and timing protocol. [Full timing report]({{CODE_FILE_URL}}/RESULTS.md)

The companion study compared CRT with byte limbs across three combinations of weight and state formats, two prompt lengths and two plane layouts. Byte limbs won ten of twelve prefill comparisons. This model card describes the two-byte F11/F12 checkpoint with Q16.16 state. The original Q16.48 MGW experiments have their own speed and memory figures. [Method comparison]({{CODE_FILE_URL}}/inference/WIDTH.md)
