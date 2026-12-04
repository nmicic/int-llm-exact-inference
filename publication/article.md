# What made exact integer TinyLlama faster on a CPU and a GPU?

For one 64-token prompt and 32 decode steps, a two-byte integer TinyLlama took 53.89 milliseconds on an RTX 5090. The original BF16 model took 93.30 milliseconds in PyTorch with CUDA graphs. On eight Ryzen 7 7700 cores the same comparison was 0.934 seconds against 1.818 seconds. The path that won on each machine used different instructions. Both returned the complete logit vectors of the same integer reference.

![Warmed median request latency on the RTX 5090 and Ryzen 7 7700, for 64+32 and 256+8 requests](https://raw.githubusercontent.com/nmicic/tinyllama-exact-inference/main/publication/request-latency.png)

## Two questions hiding in the word exact

There are two models in this comparison. One is TinyLlama-1.1B-Chat-v1.0 as shipped in BF16. The other rounds its weights to signed 16-bit integers and uses a Q16.16 state. Both checkpoint files are about 2.20 GB. To check a kernel change, we can ask for agreement on every bit of every integer logit. To check what the change of model means, we need to score both models on the same text.

We sampled 32 windows from the WikiText-2 test split and gave both models the same preceding tokens at each prediction. Their top choices agreed on 750 of 768 occasions. Each got the actual next wordpiece right 323 times. Sample perplexity moved from 17.303 to 17.327. That is a small observed difference on a small English text sample. A separate numerical sweep, including another 32 synthetic prompts, found matching integer hashes for 880 complete logit vectors on the CPU and both GPU layouts. [Dataset](https://huggingface.co/datasets/Salesforce/wikitext) · [Evaluation method](https://github.com/nmicic/tinyllama-exact-inference/blob/main/docs/REPRODUCE.md)

## The prompt and the next token are different jobs

A long prompt lets a GPU multiply many activation vectors against the same weights. We tried encoding wide integer operands as residues, multiplying the residue planes with INT8 Tensor Cores, and using the Chinese remainder theorem to reconstruct each sum. With eight-byte Q16.48 weights, CRT prefill and compact direct decode cut a 64+8 request from 112.0 to 41.0 milliseconds. Those runs produced identical wide-model logits.

The two-byte model changed the trade. A weight now fits into two byte planes and a Q16.16 activation into four. One INT8 GEMM can compute all eight pairwise products. Recombination needs shifts, adds and a correction for the signed byte representation. The earlier CRT path needed seven weight planes. For 64 tokens, the original ablation measured 5.93 milliseconds of cached CRT prefill and 3.70 milliseconds with byte limbs. Its setup memory delta dropped from 8.64 GB to 3.71 GB. [Width experiments](https://github.com/nmicic/tinyllama-exact-inference/blob/main/inference/WIDTH.md)

Most of the short request was spent decoding. Each next token reads the weights again, and the fastest GPU path used packed rows and direct integer reductions. On the Ryzen, the packed engine's prefill actually took longer than BF16's, 132 versus 98 milliseconds in the rerun. Its decode steps took 25.1 versus 53.8 milliseconds. Shortening decode to eight steps and raising the prompt length to 256 reduced the CPU's whole-request speed advantage to about 5%. [Request samples](https://github.com/nmicic/tinyllama-exact-inference/blob/main/results/narrow-cpu.json)

## What would change the conclusion?

A stronger production BF16 runtime is a different comparator. A longer context, batched independent users, different hardware or a different checkpoint can change how weight bandwidth and arithmetic trade off. A larger quality study could reveal differences the 768 tokens miss. The source, hashes, matched timings and slower alternatives make each of those questions testable. [Full report](https://github.com/nmicic/tinyllama-exact-inference/blob/main/REPORT.md)
