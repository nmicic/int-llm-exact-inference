INT_LLM ?= vendor/int-llm
PYTHON ?= python3
NVCC ?= nvcc
NATIVE_FLAGS ?= -march=native
NVCCFLAGS ?= -O3 -std=c++17
CUDA_ARCH ?= native
REPS ?= 9
BATCHES ?= 1 6 32 128
FIXTURE ?= build/kproj.bin
ORACLE_FLAGS = -std=c11 -O3 -fwrapv -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -DFP_MATH_WITH_STDIO -DFP_MATH_INT128_ALIASES

.PHONY: check bench fixture cuda cuda-bench
check: build/cpu $(FIXTURE)
	build/cpu check "$(FIXTURE)"

fixture: $(FIXTURE)

bench: build/cpu $(FIXTURE)
	build/cpu bench "$(FIXTURE)" $(REPS) $(BATCHES)

cuda: build/gpu

cuda-bench: build/gpu $(FIXTURE)
	build/gpu "$(FIXTURE)" $(REPS) $(BATCHES)

build:
	mkdir -p $@

build/oracle.o: tools/oracle.c $(INT_LLM)/llama_int.c $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) -I"$(INT_LLM)" -c $< -o $@

build/oracle.so: build/oracle.o
	$(CC) -shared $< -o $@

build/kproj.bin: tools/prepare.py build/oracle.so | build
	$(PYTHON) tools/prepare.py --oracle build/oracle.so --output $@

build/cpu: src/cpu.cpp src/spike.hpp build/oracle.o | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fwrapv $(NATIVE_FLAGS) -Wall -Wextra $< build/oracle.o -o $@

build/gpu: src/gpu.cu src/spike.hpp | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $< -lcublas -o $@

.PHONY: variants check-variants cuda-folded
variants: build/cpu-variants
cuda-folded: build/gpu-folded

build/cpu-variants: src/cpu_variants.cpp src/cpu.cpp src/spike.hpp build/oracle.o | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fwrapv $(NATIVE_FLAGS) $< build/oracle.o -o $@

build/range-probe: validation/range_probe.cpp src/spike.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fwrapv -Isrc $< -o $@

check-variants: build/cpu-variants build/range-probe $(FIXTURE)
	build/range-probe "$(FIXTURE)"
	build/cpu-variants "$(FIXTURE)" 1 1 6
	$(PYTHON) validation/textbook.py "$(FIXTURE)" --selftest

build/gpu: src/gpu_common.cuh
build/gpu-folded: src/gpu.cu src/spike.hpp src/gpu_common.cuh src/gpu_folded.cuh | build
	$(NVCC) $(NVCCFLAGS) -DCRT_FOLDED -arch=$(CUDA_ARCH) $< -lcublas -o $@

build/model.o: inference/model.c inference/model.h $(INT_LLM)/llama_int.c $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) -I"$(INT_LLM)" -c $< -o $@

build/infer-cpu: inference/bench.cpp inference/model.h build/model.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 $< build/model.o -o $@

build/device_math.cuh: inference/device_math.py $(INT_LLM)/fp_math.h | build
	$(PYTHON) $< "$(INT_LLM)/fp_math.h" $@

build/infer-gpu: inference/gpu.cu inference/kernels.cuh inference/bench.cpp inference/model.h src/gpu_folded.cuh src/gpu_common.cuh src/spike.hpp build/model.o build/device_math.cuh
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) --default-stream per-thread -DINFERENCE_CUDA -Isrc -Ibuild inference/gpu.cu inference/bench.cpp build/model.o -lcublas -o $@

OMP_FLAGS ?= -fopenmp
build/parallel_forward.inc: inference/parallel_forward.py $(INT_LLM)/llama_int.c | build
	$(PYTHON) $< "$(INT_LLM)/llama_int.c" $@

build/parallel-model.o: inference/model.c inference/model.h build/parallel_forward.inc $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) -DINFERENCE_OMP -Ibuild -I"$(INT_LLM)" -c $< -o $@

build/infer-omp: inference/cpu.cpp inference/bench.cpp inference/model.h inference/plan.hpp src/cpu_folded.hpp src/cpu_dot.hpp src/spike.hpp build/parallel-model.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fwrapv $(NATIVE_FLAGS) $(OMP_FLAGS) -DINFERENCE_OMP -Isrc inference/cpu.cpp inference/bench.cpp build/parallel-model.o -o $@

build/cpu build/cpu-variants: src/cpu_dot.hpp
build/cpu-variants: src/cpu_folded.hpp
build/infer-gpu: inference/plan.hpp

build/fold-check: validation/fold_check.cpp src/cpu_folded.hpp src/cpu_dot.hpp src/spike.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fwrapv $(NATIVE_FLAGS) -Isrc $< -o $@

.PHONY: check-fold
check-fold: build/fold-check
	build/fold-check

PRECISION_LADDER ?= vendor/precision-ladder
LADDER_LLAMA = $(PRECISION_LADDER)/src/llama
build/mgwi-model.o: inference/model.c inference/model.h $(LADDER_LLAMA)/llama_int.c $(LADDER_LLAMA)/fp_math.h $(LADDER_LLAMA)/safetensors.h $(LADDER_LLAMA)/tokenizer.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) -DINFERENCE_MGWI -I"$(LADDER_LLAMA)" -c $< -o $@

Q16_REF_FLAGS ?=
build/width-oracle: inference/bench.cpp inference/q16_reference.cpp inference/fixed_ops.hpp inference/q16_scale.hpp inference/model.h inference/plan.hpp src/spike.hpp $(INT_LLM)/fp_math.h build/mgwi-model.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(Q16_REF_FLAGS) -std=c++17 -O3 -fwrapv -DINFERENCE_Q16_REFERENCE -Isrc -I"$(INT_LLM)" $< inference/q16_reference.cpp build/mgwi-model.o -o $@

build/width-gpu: inference/gpu.cu inference/kernels.cuh inference/bench.cpp inference/model.h inference/plan.hpp src/gpu_folded.cuh src/gpu_common.cuh src/spike.hpp build/mgwi-model.o build/device_math.cuh
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) --default-stream per-thread -DINFERENCE_CUDA -Isrc -Ibuild inference/gpu.cu inference/bench.cpp build/mgwi-model.o -lcublas -o $@
build/infer-gpu build/width-gpu: inference/width.cuh
build/infer-gpu build/width-gpu: inference/fixed_ops.hpp inference/q16_scale.hpp
build/infer-gpu build/width-gpu build/width-edges: inference/packed_dot.hpp

build/width-edges: validation/width_edges.cu inference/plan.hpp inference/width.cuh inference/q16_scale.hpp inference/model.h src/gpu_folded.cuh src/gpu_common.cuh src/spike.hpp | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -Isrc -Iinference $< -lcublas -o $@

# Exact Q16.16 CPU engine with bit-packed rows; q16-ref is linked in as its control.
Q16_FAST_FLAGS ?= $(NATIVE_FLAGS) $(OMP_FLAGS)
build/width-fast: inference/bench.cpp inference/q16_fast.cpp inference/q16_reference.cpp inference/packed_dot.hpp inference/fixed_ops.hpp inference/q16_scale.hpp inference/model.h inference/plan.hpp src/spike.hpp $(INT_LLM)/fp_math.h build/mgwi-model.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(Q16_FAST_FLAGS) -std=c++17 -O3 -fwrapv -DINFERENCE_Q16_REFERENCE -DINFERENCE_Q16_FAST -Isrc -I"$(INT_LLM)" $< inference/q16_fast.cpp inference/q16_reference.cpp build/mgwi-model.o -o $@

build/packed-edges: validation/packed_edges.cpp inference/packed_dot.hpp inference/q16_scale.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(Q16_FAST_FLAGS) -std=c++17 -O3 -fwrapv -Iinference $< -o $@

.PHONY: check-packed
check-packed: build/packed-edges
	build/packed-edges

# GPU self-test of the INFER_FAST kernels against the kernels they replace.
build/fast-edges: validation/fast_edges.cu inference/kernels.cuh inference/width.cuh inference/packed_dot.hpp inference/fixed_ops.hpp inference/q16_scale.hpp inference/model.h src/gpu_common.cuh build/device_math.cuh | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -Isrc -Iinference -Ibuild $< -lcublas -o $@

# Host memory read bandwidth, the ceiling for a bandwidth-bound kernel.
build/read-bandwidth: validation/read_bandwidth.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 $(NATIVE_FLAGS) $(OMP_FLAGS) $< -o $@

build/wide-digits: experiments/wide-digits/narrow_gemv.cu experiments/wide-digits/narrow_gpu.cuh experiments/wide-digits/narrow.h | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -Iexperiments/wide-digits $< -lcublas -lcublasLt -o $@

build/export-wide: $(INT_LLM)/llama_int.c $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) -I"$(INT_LLM)" $< -o $@

build/host-digits.o: inference/model.c inference/model.h inference/wide_cpu.inc experiments/wide-digits/narrow.h $(INT_LLM)/llama_int.c $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) $(OMP_FLAGS) -DINFERENCE_WIDE_DIGITS -I"$(INT_LLM)" -Iexperiments/wide-digits -c $< -o $@

build/wide-cpu: inference/bench.cpp inference/model.h build/host-digits.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 $(OMP_FLAGS) -DINFERENCE_WIDE_DIGITS $< build/host-digits.o -o $@

build/llama_int_patched.c: $(INT_LLM)/llama_int.c experiments/wide-digits/oracle-hooks.patch | build
	patch -s -o "$@.tmp" "$<" experiments/wide-digits/oracle-hooks.patch
	mv "$@.tmp" "$@"

build/wide-cpu-prototype: experiments/wide-digits/llama_narrow.c experiments/wide-digits/narrow.h build/llama_int_patched.c $(INT_LLM)/fp_math.h $(INT_LLM)/safetensors.h $(INT_LLM)/tokenizer.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ORACLE_FLAGS) $(NATIVE_FLAGS) $(OMP_FLAGS) -I"$(INT_LLM)" -Ibuild $< -o $@
