# Measurement files

| Evidence | Contents |
|---|---|
| [narrow-gpu.json](narrow-gpu.json), [narrow-cpu.json](narrow-cpu.json) | Release reruns. Each row describes one engine, workload and order. The pair is prefill milliseconds and total decode milliseconds for one request. Pool the ten pairs per engine and shape, sum within each pair, then take the median. |
| [exactness](exactness), [quality.json](quality.json) | One SHA-256 per full logit file and configuration. The quality file includes one score row per held-out window, plus whole-sample and paired window-bootstrap summaries. |
| [narrow-dispatch.json](narrow-dispatch.json) | Separate CUPTI trace of the final byte-limb and BF16 paths on 64+32, including graph-replay counts, selected kernels and host transfer sizes. |
| [wide-rerun.json](wide-rerun.json), [wide-short.json](wide-short.json), [wide-bf16.json](wide-bf16.json) | Release wide reruns. Four integer backends in both orders, plus the BF16 graph control for 64+8 and 6+8. |
| [wide-digit-sweep.txt](wide-digit-sweep.txt) | An independently rebuilt alternative wide projection executable. Includes the 155-matrix numerical gate, both FP16 layouts and fastest sweep times. |
| [gpu-fast.json](gpu-fast.json), [cpu-fast.json](cpu-fast.json) | Earlier full-request optimization sweeps and the individual switches. The `source` and binary SHA fields identify original measurement builds. The release has a fresh Git history. |
| [inference.json](inference.json), [width-inference.json](width-inference.json), [width-decode32.json](width-decode32.json), [width-cpu.json](width-cpu.json), [width-dispatch.json](width-dispatch.json) | Earlier end-to-end wide and narrow controls. These use their recorded repetition counts, graph policy and activation widths. |
| [projection-review](projection-review) | Standalone 256 × 2,048 projection. Includes isolated and sustained calls, sweep order, batch size, baseline and division-free CRT, and CPU variants. |

All GB values in the report are decimal. The timing JSON uses bytes. Decode step counts exclude the initial output of the prefill. Floating-point logit digests describe the chosen floating configuration and can change with another software stack or hardware.
