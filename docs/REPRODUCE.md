# Reproduce the measurements

The native targets require a 64-bit little-endian host, a C11 compiler with signed 128-bit integers, a C++17 compiler and Make. The measured CPU build used GCC and OpenMP on Linux. The GPU build used CUDA 12.8, cuBLAS and `sm_120`. Python 3.10 or later drives validation. Run commands from the repository root. Allow space for the 2.20 GB BF16 source, a separate 2.20 GB MGWI, temporary conversion files and, optionally, the 8.80 GB wide checkpoint. Files can live outside the repository.

## Small numerical gate

This reconstructs a 4.33 MB projection fixture using hashed byte ranges from the original checkpoint. Set `CHECKPOINT` to an existing BF16 SafeTensors file for an offline run.

```sh
make check check-variants check-fold
make build/device_math.cuh
python3 validation/math_headers.py --device-header build/device_math.cuh
```

## Model and binaries

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
mkdir -m 755 -p models work
python tools/checkpoint.py fetch models/bf16
python tools/checkpoint.py pack models/bf16 models/tinyllama.mgwi
make -j4 build/width-fast build/width-oracle check-packed Q16_REF_FLAGS='-march=native -fopenmp'
make -j4 build/width-gpu build/width-edges build/fast-edges CUDA_ARCH=sm_120
build/width-edges
build/fast-edges
```

The fetcher verifies every file against the pinned model revision. The converter reads regular files and refuses to replace an output file. It also refuses a destination directory that other users can write to, which is what `mkdir` creates under a umask of 002. `tools/checkpoint.py` creates a missing `models/` without that access and names the `chmod` to run for an existing directory. The model directory uses the original `config.json`, `model.safetensors` and `tokenizer.json`. The loader accepts the MGWI file directly. CUDA targets can be skipped on a CPU-only machine. The packed CPU implementation selects its AVX-512 VNNI/VBMI path at compile time. Build on the target CPU with `-march=native`. Other supported compilers can use the scalar arithmetic path. The published CPU timing is for the Ryzen build.

With Apple Clang on Apple silicon, build the serial CPU reference and portable narrow and wide engines with `make -j4 build/width-oracle build/width-fast build/wide-cpu check-packed OMP_FLAGS=`. The packed edge test exercises the int64 fallback on this architecture.

## Run one request

```sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0-7 build/width-fast models/tinyllama.mgwi q16-fast inference/prompts/map.ids 32 5 1 work/cpu.bin

INFER_PRECISION=mgwi-q16 INFER_GRAPH=1 INFER_FAST=words,norm,attend,tables,cache,limbs \
  build/width-gpu models/tinyllama.mgwi mixed inference/prompts/map.ids 32 5 2 work/gpu.bin
cmp work/cpu.bin work/gpu.bin
```

Choose one hardware thread per physical core for CPU timing. Substitute the corresponding CPU numbers on your machine. The input is a whitespace-separated sequence of vocabulary IDs. Positional arguments after the prompt give decode steps, measured repetitions, warmups and the optional logit file. A 64+32 request evaluates the prompt, then performs 32 KV-cached decode steps. It returns 33 vocab-sized vectors and greedy choices. Each integer file holds little-endian int64 Q16.48 values. Q16.16 results use an exact left shift of 32 bits for this common file interface. The memory-saving GPU command uses `stream-mixed` in place of `mixed`.

## PyTorch control and paired timings

Use the PyTorch build for the device being tested, with Transformers 4.55.4. The recorded GPU build was PyTorch 2.8.0+cu128 and the CPU build was 2.8.0+cpu. The control explicitly requests BF16 weights and scaled dot-product attention. `inference/float_bench.py --dtype float32` times the same control in FP32. The CUDA control uses static KV storage, graph replay, pinned host logit buffers and reused input/output buffers. The CPU control uses eager inference.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.55.4
python evaluation/benchmark.py cuda models/tinyllama.mgwi models/bf16 work/gpu-timings.json \
  --cases 64+32 256+8 --engines cached streamed crt bf16
```

In a CPU environment, install torch from `https://download.pytorch.org/whl/cpu` with the same version. Set the thread variables above.

```sh
taskset -c 0-7 python evaluation/benchmark.py cpu models/tinyllama.mgwi models/bf16 work/cpu-timings.json \
  --cases 64+32 256+8 --engines packed bf16
```

The runner reverses engine order in the second round. Each process loads its model and performs two warmups and five measured requests by default. It records both phase durations for each request and checks the integer logit file against its published digest. Compute each request latency by summing its own prefill and decode sample before taking the median. Tokenization, file I/O, model loading and graph construction are outside the timer. Feedback, host-visible logits and greedy selection are inside. Start-up costs, peak memory, continuous batching and concurrent serving require their own measurements.

## Held-out predictions and broader exactness

The release includes hashes and aggregate statistics. The case generator obtains the text from the pinned WikiText-2 raw test split. Generated token sequences and the full 32,000-way logits stay in the local work directory. The supplied ranking, NLL and perplexity measurements use the original BF16 model and the complete fixed-point engine. The evaluation does not isolate weight rounding from activation rounding or the choice of nonlinearities.

```sh
python -m pip install pyarrow==17.0.0 tokenizers==0.21.4
curl -fL 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet' -o work/test.parquet
python evaluation/cases.py work/test.parquet models/bf16/tokenizer.json work/cases.json
mkdir -p work/exactness
taskset -c 0-7 python evaluation/integer.py reference models/tinyllama.mgwi work/cases.json work/exactness/reference.json
taskset -c 0-7 python evaluation/integer.py cpu models/tinyllama.mgwi work/cases.json work/exactness/cpu.json
python evaluation/integer.py cached models/tinyllama.mgwi work/cases.json work/exactness/cached.json --save-quality-logits work/logits
python evaluation/integer.py streamed models/tinyllama.mgwi work/cases.json work/exactness/streamed.json
python evaluation/quality.py models/bf16 work/cases.json work/logits work/quality.json
python evaluation/verify.py --directory work/exactness --quality work/quality.json --cases work/cases.json
python validation/teacher.py models/tinyllama.mgwi
```

`evaluation/verify.py` with no arguments checks the committed evidence offline using the Python standard library. The generator shuffles rows with seed 260937693, picks 32 different eligible paragraphs, and selects one random in-paragraph offset for each. The 8–96 token prefixes have no added BOS. Every position predicts the next original token, including after a disagreement. Thirty-two additional greedy runs cover lengths 1–256, including boundaries around the prefill dispatch threshold. WikiText training overlap for TinyLlama is unknown. [WikiText-2 dataset card](https://huggingface.co/datasets/Salesforce/wikitext)

Two further checks go beyond the pinned manifest. The first compares the optimized engines with the reference on seeded prompts of 257, 511, 512, 1,000 and 2,047 tokens. The second scores the same 32 windows with other floating configurations and counts, for every pair including the fixed-point model, how often the top choice is the same. Name each machine with `--host`, copy the score files to one place and give them all to `table`. A score file holds token IDs of the text and stays in the work directory.

On the Ryzen, run the CPU checks with the thread settings above.

```sh
taskset -c 0-7 python validation/long_prompts.py models/tinyllama.mgwi work/long-ryzen.json --engines cpu
taskset -c 0-7 python evaluation/float_agreement.py score models/bf16 work/cases.json work/ryzen-scores.json --host 'Ryzen 7 7700' --configs bfloat16:cpu float32:cpu
```

On the GPU server, include the two CUDA layouts, the host CPU and the integer teacher-forced logits saved above.

```sh
python validation/long_prompts.py models/tinyllama.mgwi work/long-gpu.json --engines cached streamed cpu
python evaluation/float_agreement.py score models/bf16 work/cases.json work/gpu-scores.json --host 'RTX 5090 host' --configs bfloat16:cuda float32:cuda float16:cuda bfloat16:cpu float32:cpu --logits work/logits
```

Place the two score files together to regenerate all eight rows in their published order.

```sh
python evaluation/float_agreement.py table work/gpu-scores.json work/ryzen-scores.json --output work/float-agreement-counts.json
```

## Wide checkpoint and projections

```sh
make -j4 build/export-wide build/infer-cpu
build/export-wide models/bf16 --export-native models/tinyllama.mgw
make -j4 build/infer-gpu build/wide-digits CUDA_ARCH=sm_120
build/infer-cpu models/tinyllama.mgw upstream inference/prompts/map.ids 8 1 0 work/wide-map.bin
python evaluation/wide.py models/tinyllama.mgw work/wide-map.bin work/wide.json
build/infer-cpu models/tinyllama.mgw upstream inference/prompts/france.ids 8 1 0 work/wide-france.bin
python evaluation/wide.py models/tinyllama.mgw work/wide-france.bin work/wide-short.json --prompt france
build/wide-digits models/tinyllama.mgw --sweep
```

The wide runner checks every output byte for every backend, replay order and repetition. The separate digit experiment times a full sweep of projection matrices. The latter omits attention, other transformer operations, token feedback and sampling. [Formats and CRT results](../inference/WIDTH.md)

## GPU dispatch check

The release trace uses NVIDIA's CUDA 12.8 CUPTI trace-injection sample. Build the sample, set `TRACER` to its shared library, and expose its `libcupti` directory to the dynamic loader. Use one measured request and zero warmups. The trace files are large, so the repository includes a compact summary with their hashes.

```sh
CUDA_INJECTION64_PATH="$TRACER" INFER_PRECISION=mgwi-q16 INFER_GRAPH=1 INFER_FAST=words,norm,attend,tables,cache,limbs \
  build/width-gpu models/tinyllama.mgwi mixed inference/prompts/map.ids 32 1 0 > work/integer.trace 2>&1
CUDA_INJECTION64_PATH="$TRACER" python inference/float_bench.py models/bf16 inference/prompts/map.ids \
  --steps 32 --reps 1 --warmups 0 --reuse-io > work/bf16.trace 2>&1
python validation/dispatch.py work/integer.trace work/bf16.trace > work/dispatch.json
```

## Compare CRT and byte limbs at both widths

Build `build/infer-cpu`, `build/width-oracle`, `build/width-gpu`, `build/infer-gpu` and `build/fast-edges` as above. Regenerate the gold for each combination of checkpoint and state. For the F11/F12 checkpoint the `upstream` backend of the MGWI loader preserves Q16.48 state. `q16-ref` selects the separately defined Q16.16 reference.

```sh
mkdir -p work/gold
for size in 64 256; do
    prompt=inference/prompts/map.ids
    if [ "$size" = 256 ]; then prompt=inference/width_prompts/map256.ids; fi
    build/infer-cpu models/tinyllama.mgw upstream "$prompt" 8 1 0 "work/gold/wide-$size.bin"
    build/width-oracle models/tinyllama.mgwi upstream "$prompt" 8 1 0 "work/gold/int16-$size.bin"
    build/width-oracle models/tinyllama.mgwi q16-ref "$prompt" 8 1 0 "work/gold/q16-$size.bin"
done
build/infer-cpu models/tinyllama.mgw upstream inference/prompts/map.ids 32 1 0 work/gold/wide-64-32.bin
build/fast-edges
python evaluation/prefill_methods.py models/tinyllama.mgw models/tinyllama.mgwi work/gold work/methods.json --bf16 models/bf16
python evaluation/check_methods.py --gpu-only --gpu work/methods.json
```

All GPU timing configurations check the full CPU vectors. The byte-limb/full-MGW path uses 64-bit activations and exact sparse corrections. The GPU runner checks the INT32 plane-product bounds. To repeat the optional stage trace, collect a single profiled `mixed` request for each 64- and 256-token prompt with the wide weights, `INFER_GRAPH=1`, eight decode steps, one repetition and zero warmups. For limbs, set `INFER_FAST=limbs`. For CRT leave it unset. Name these four CUPTI files `{limbs,crt}-{64,256}.trace` and run `python validation/wide_trace.py work work/trace.json`.

## Original wide weights on the CPU

On the target Linux host, build with its native ISA and OpenMP. Use eight physical cores and the thread settings in the CPU instructions above for the reported Ryzen configuration.

```sh
make -j4 build/wide-cpu build/infer-cpu
taskset -c 0-7 python evaluation/wide_cpu.py models/tinyllama.mgw models/bf16 work/gold work/wide-cpu.json
taskset -c 0-7 python validation/wide_cpu_prefixes.py models/tinyllama.mgw work/wide-prefixes.json
python evaluation/check_methods.py --gpu work/methods.json --cpu work/wide-cpu.json
python tools/generate.py models/tinyllama.mgw models/bf16/tokenizer.json 'The capital of France is' --engine wide-cpu
```

`cpu-digits` runs batched prefill and direct decode. `cpu-digits-serial` traverses the same prompt one token at a time through the same arithmetic. `build/wide-cpu` also accepts `upstream` for the wide serial forward. The GPU generation options for the original MGW are `wide-cuda` and `wide-cuda-stream`.

To repeat the earlier four-prompt decode-only comparison, build the separate threaded prototype and run both modes on the original MGW. The expected 80 token IDs are the four reference arrays in the pinned upstream FP16 benchmark. Each run should report 80/80. For a numerical trace, repeat each mode with a distinct `NW_HASH_TRACE` file and compare the files. Tracing was disabled for the timed runs. [Recorded medians and trace hashes](../results/wide-cpu-prototype.json) · [Upstream reference arrays](https://github.com/nmicic/int-llm/blob/0b4b6d04eb3e9e969d125804a154309eed3be9de/gpu/bench_full_fp16.cu)

```sh
make build/wide-cpu-prototype
for mode in oracle vnni vnni oracle oracle vnni; do
    NW_MODE="$mode" NW_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores \
        build/wide-cpu-prototype models/tinyllama.mgw --native \
        --ref-dir experiments/wide-digits --benchmark --profile
done
```
