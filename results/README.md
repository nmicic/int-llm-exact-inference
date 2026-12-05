# Measurement files

| Evidence | Contents |
|---|---|
| [narrow-gpu.json](narrow-gpu.json), [narrow-cpu.json](narrow-cpu.json) | Release reruns. Each row describes one engine, workload and order. The pair is prefill milliseconds and total decode milliseconds for one request. Pool the ten pairs per engine and shape, sum within each pair, then take the median. |
| [repeatability](repeatability) | Three clean-build timing sessions per device (30 whole requests per engine and shape), three additional 64-token prompts per device, and a repeat of the twelve GPU prefill comparisons. |
| [control-fp32-cpu.json](control-fp32-cpu.json) | One further CPU session with the `fp32` engine of `evaluation/benchmark.py` beside `packed` and `bf16`. Same layout as the release reruns. |
| [exactness](exactness), [quality.json](quality.json) | One SHA-256 per full logit file and configuration. The quality file includes one score row per held-out window, plus whole-sample and paired window-bootstrap summaries. |
| [long-prompts-ryzen.json](long-prompts-ryzen.json), [long-prompts-rtx5090.json](long-prompts-rtx5090.json) | Seeded token prompts of 257 to 2,047 positions. One digest per prompt and per complete logit file, after every listed engine matched the signed-128 reference. |
| [float-agreement.json](float-agreement.json) | Mean NLL, correct top choices and pairwise agreement over 768 labels for the fixed-point model, FP32 and BF16 on three devices, and FP16 on the RTX 5090. The per-label choices stay local, like the case manifest. |
| [narrow-dispatch.json](narrow-dispatch.json) | Separate CUPTI trace of the final byte-limb and BF16 paths on 64+32, including graph-replay counts, selected kernels and host transfer sizes. |
| [wide-rerun.json](wide-rerun.json), [wide-short.json](wide-short.json), [wide-bf16.json](wide-bf16.json) | Release wide reruns. Four integer backends in both orders, plus the BF16 graph control for 64+8 and 6+8. |
| [wide-digit-sweep.txt](wide-digit-sweep.txt) | An independently rebuilt alternative wide projection executable. Includes the 155-matrix numerical gate, both FP16 layouts and fastest sweep times. |
| [prefill-methods.json](prefill-methods.json), [wide-cpu-oracles.json](wide-cpu-oracles.json) | Twelve fresh CRT-versus-limb paired comparisons, including both formerly unmeasured original/streamed CRT cases. The new serial CPU digests cover each checkpoint and activation precision independently. |
| [wide-method-dispatch.json](wide-method-dispatch.json), [wide-digit-sweep-rerun.txt](wide-digit-sweep-rerun.txt) | Cached Q16.48 stage traces, full decode projection-kernel times and a rerun of the separate 155-matrix sweep. |
| [wide-cpu-prototype.json](wide-cpu-prototype.json) | Earlier four-prompt prototype rebuilt locally on the measured Ryzen. Six untraced timing runs, 80 expected tokens per run and the digest from four separate 102-forward trace runs. |
| [wide-cpu-methods.json](wide-cpu-methods.json), [wide-cpu-prefixes.json](wide-cpu-prefixes.json) | Integrated original-Q16.48 VNNI CPU engine. Whole-request samples for batched, token-major and BF16, plus greedy and teacher-forced tile-boundary gates against serial wide. |
| [gpu-wide.json](gpu-wide.json) | Earlier full-model Q16.48 limb sweep. `mixed:limbs` is cached byte prefill, `stream-mixed:limbs` streams the digit planes. |
| [gpu-fast.json](gpu-fast.json), [cpu-fast.json](cpu-fast.json) | Earlier full-request optimization sweeps and the individual switches. The `source` and binary SHA fields identify original measurement builds. The release has a fresh Git history. |
| [inference.json](inference.json), [width-inference.json](width-inference.json), [width-decode32.json](width-decode32.json), [width-cpu.json](width-cpu.json), [width-dispatch.json](width-dispatch.json) | Earlier end-to-end wide and narrow controls. These use their recorded repetition counts, graph policy and activation widths. |
| [projection-review](projection-review) | Standalone 256 × 2,048 projection. Includes isolated and sustained calls, sweep order, batch size, baseline and division-free CRT, and CPU variants. |

All GB values in the report are decimal. The timing JSON uses bytes. Decode step counts exclude the initial output of the prefill. Floating-point logit digests describe the chosen floating configuration and can change with another software stack or hardware.
