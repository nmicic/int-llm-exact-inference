# What made exact integer TinyLlama faster on a CPU and a GPU?

For one 64-token prompt and 32 decode steps, a two-byte integer TinyLlama took 53.89 milliseconds on an RTX 5090. The original BF16 model took 93.30 milliseconds in PyTorch with CUDA graphs. On eight Ryzen 7 7700 cores the same comparison was 0.934 seconds against 1.818 seconds. The path that won on each machine used different instructions. Both returned the complete logit vectors of the same integer reference.

![Warmed median request latency on the RTX 5090 and Ryzen 7 7700, for 64+32 and 256+8 requests](https://raw.githubusercontent.com/nmicic/int-llm-exact-inference/v0.1.0-rc.3/publication/request-latency.png)

## Two questions hiding in the word exact

There are two models in this comparison. One is TinyLlama-1.1B-Chat-v1.0 as shipped in BF16. The other rounds its weights to signed 16-bit integers and uses a Q16.16 state. Both checkpoint files are about 2.20 GB. To check a kernel change, we can ask for agreement on every bit of every integer logit. To check what the change of model means, we need to score both models on the same text.

We sampled 32 windows from the WikiText-2 test split and gave both models the same preceding tokens at each prediction. Their top choices agreed on 750 of 768 occasions. Each got the actual next wordpiece right 323 times. Sample perplexity moved from 17.303 to 17.327. That is a small observed difference on a small English text sample. A separate numerical sweep, including another 32 synthetic prompts, found matching integer hashes for 880 complete logit vectors on the CPU and both GPU layouts. [Dataset](https://huggingface.co/datasets/Salesforce/wikitext) · [Evaluation method](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/docs/REPRODUCE.md)

## The prompt and the next token are different jobs

A long prompt lets a GPU multiply many activation vectors against the same weights. We tried two ways of expressing a fixed-point projection on INT8 Tensor Cores. The residue method multiplies modulo several small integers, then reconstructs the sum with the Chinese remainder theorem. The byte method splits operands into digits and combines the products by place value. Each engine has to recover the same dot product before moving to the next layer.

We tested three weight/state combinations, two prompt lengths and two ways to store the weight planes. Byte limbs finished prefill sooner in ten of twelve comparisons, including every streamed case. The exception was worth investigating. With Q16.48 state and a 256-token prompt, caching CRT planes saved 8–9% of prefill time and required about three times the memory. At 64 tokens with the original wide weights, cached limbs took 7.96 ms and 4.72 GB, compared with CRT's 11.72 ms and 16.32 GB. The complete wide 64+8 request took 37.24 ms for integer limbs and 26.49 ms for PyTorch BF16. [All twelve comparisons](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/inference/WIDTH.md)

![CRT time divided by byte-limb time for twelve same-format RTX 5090 prefill comparisons. Only the two cached Q16.48 cases at 256 tokens favor CRT.](https://raw.githubusercontent.com/nmicic/int-llm-exact-inference/v0.1.0-rc.3/publication/prefill-methods.png)

The two-byte model that leads the request table uses two weight bytes and four activation bytes. One stacked INT8 GEMM computes all eight partial products. The original wide weights can also be represented losslessly using a grid for each row and a sparse correction for roughly 0.9% of its entries. That retains every original wide projection value. [Implementations](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/RESULTS.md)

Most of the short request was spent decoding. Each next token reads the weights again, and the fastest GPU path used packed rows and direct integer reductions. On the Ryzen, the packed engine's prefill actually took longer than BF16's, 132 versus 98 milliseconds in the rerun. Its decode steps took 25.1 versus 53.8 milliseconds. Shortening decode to eight steps and raising the prompt length to 256 reduced the CPU's whole-request speed advantage to about 5%. [Request samples](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/results/narrow-cpu.json)

For the original wide weights, the new Ryzen runner cut prefill from 2.78 seconds to 0.81 seconds at 64 tokens by processing several positions against the same rows. Its 47.08 ms decode step beat BF16's 53.66 ms. The full 64+32 request ran in 2.315 seconds, while BF16 finished in 1.815 seconds. The faster decode and the slower request are both measured results. [Wide CPU timings](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/results/wide-cpu-methods.json)

## What would change the conclusion?

A stronger production BF16 runtime is a different comparator. A longer context, batched independent users, different hardware or a different checkpoint can change how weight bandwidth and arithmetic trade off. A larger quality study could reveal differences the 768 tokens miss. The source, hashes, matched timings and slower alternatives make each of those questions testable. [Full report](https://github.com/nmicic/int-llm-exact-inference/blob/v0.1.0-rc.3/RESULTS.md)
