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
mkdir -p models work
python tools/checkpoint.py fetch models/bf16
python tools/checkpoint.py pack models/bf16 models/tinyllama.mgwi
make -j4 build/width-fast build/width-oracle check-packed Q16_REF_FLAGS='-march=native -fopenmp'
make -j4 build/width-gpu build/width-edges build/fast-edges CUDA_ARCH=sm_120
build/width-edges
build/fast-edges
```

The fetcher verifies every file against the pinned model revision. The converter reads regular files and refuses to replace an output file. The model directory uses the original `config.json`, `model.safetensors` and `tokenizer.json`. The loader accepts the MGWI file directly. CUDA targets can be skipped on a CPU-only machine. The packed CPU implementation selects its AVX-512 VNNI/VBMI path at compile time. Build on the target CPU with `-march=native`. Other supported compilers can use the scalar arithmetic path. The published CPU timing is for the Ryzen build.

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

Use the PyTorch build for the device being tested, with Transformers 4.55.4. The recorded GPU build was PyTorch 2.8.0+cu128 and the CPU build was 2.8.0+cpu. The control explicitly requests BF16 weights and scaled dot-product attention. The CUDA control uses static KV storage, graph replay, pinned host logit buffers and reused input/output buffers. The CPU control uses eager inference.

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
