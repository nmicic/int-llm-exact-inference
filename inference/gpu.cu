#include "gpu_folded.cuh"
#include "kernels.cuh"
#include "plan.hpp"
#include <array>
#include <map>
#include <memory>
#include <sstream>

#include "width.cuh"

struct Weight {
    int rows, k;
    Parameter source;
    unsigned fraction = 48;
    Buffer<uint16_t> compact;
    Buffer<uint32_t> words, word_offset; // word rows (width.cuh) and each row's first word
    Buffer<uint8_t> word_count;          // weights per word in each row
    Buffer<int8_t> limb_planes;          // cached low and high byte planes
    Buffer<int32_t> row_sum;             // each row's weight sum: byte limbs with a Q16.16 state
    Buffer<int64_t> wide_sum;            // each row's plane sum: byte limbs with a Q16.48 state
    Buffer<uint8_t> grid;                // each row's power-of-two grid (Q16.48 weights)
    Buffer<uint32_t> tail_offset, tail_column; // Q16.48 weights off their row's grid
    Buffer<int64_t> tail_value;
    Buffer<int8_t> planes;
    Fold fold{};
    Plan plan{};
};

template<class T> struct State {
    Buffer<T> sine, cosine, keys, values;
    Buffer<T> hidden, normalized, query, key, value, attention, delta, gate, up, logits;
};

struct Runtime {
    Shape s;
    bool crt, compact, mixed, stream, q16_weights, q16_state;
    // INFER_FAST options for the Q16.16 state: word rows for the direct kernel,
    // the norm and attention kernels with short serial paths, and tables for
    // SiLU and the softmax exponential.
    bool words = false, fast_norm = false, fast_attend = false;
    bool direct_cache = false; // keys and values are projected straight into the cache
    bool limbs = false;        // batched projections use byte limbs in place of CRT residues
    Buffer<int32_t> silu_table, exp_table;
    int attend_decode = 1024, attend_prompt = 128; // threads per attend_q16 block
    int split_warps = 4096;                        // warps a direct_words launch may spread its rows over
    Buffer<int> invalid_pack;
    int64_t scale;
    cublasHandle_t handle{};
    std::vector<Weight> weights;
    std::vector<Parameter> norms;
    Parameter embedding;
    State<int64_t> wide;
    State<int32_t> narrow;
    std::vector<int32_t> host_logits;
    Buffer<int> ids;
    Buffer<int8_t> input_planes, streamed_weights;
    Buffer<int64_t> transposed; // activations by column, for the tail of the Q16.48 byte limbs
    Buffer<int32_t> dots;
    std::map<int,int> pass_counts;
    size_t weight_bytes = 0, global_bytes = 0, stream_bytes = 0, tail_weights = 0;
    std::map<int, cudaGraphExec_t> graphs;
};
static std::unique_ptr<Runtime> runtime;
static int pad(int n) { return (n + 7) / 8 * 8; }

__global__ void pack_compact(const int64_t *src, int count, uint16_t *out, int *invalid) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t w = src[i];
    uint64_t mag = w < 0 ? uint64_t(0) - uint64_t(w) : uint64_t(w);
    int shift = max(0, 64 - __clzll(mag) - 8);
    uint16_t code = uint16_t(mag >> shift) | uint16_t(shift << 8) | uint16_t(w < 0 ? 0x8000 : 0);
    out[i] = code;
    if (wide_weight(code) != w) atomicExch(invalid, 1);
}

template<class T>
static void prepare(Runtime &r, const T *host, int rows, int k, unsigned fraction, bool with_planes) {
    if (r.q16_state && fraction > 16)
        throw std::runtime_error("packed projection must be exactly representable in Q16.16");
    Weight w{};
    w.rows = rows;
    w.k = k;
    w.fraction = fraction;
    int count = rows * k;
    auto raw = upload(host, count);
    if constexpr (sizeof(T) < 8) {
        unsigned bits = r.q16_state ? 32 : 64;
        w.plan = full_plan(host, rows, k, bits);
        u128 row_l1 = (w.plan.width >> bits) << w.plan.shift;
        if (row_l1 > uint64_t(INT64_MAX) / (r.q16_state ? (uint64_t(1) << 31) : UINT32_MAX))
            throw std::runtime_error("row exceeds direct split-accumulator bound");
    } else {
        if (with_planes && !r.limbs) w.plan = full_plan(host, rows, k);
        if (r.compact) {
            w.compact = allocate<uint16_t>(count);
            pack_compact<<<blocks(count),256>>>(raw->ptr, count, w.compact->ptr, r.invalid_pack->ptr);
            ck(cudaGetLastError());
            r.weight_bytes += w.compact->n * sizeof(uint16_t);
        }
    }
    bool limb_rows = with_planes && r.limbs;
    if constexpr (sizeof(T) == 4) {
        if (limb_rows) throw std::runtime_error("byte limbs take int16 or Q16.48 weights");
    }
    if (limb_rows && !r.q16_state) {
        if constexpr (sizeof(T) == 8) {
            WideLimbRows m = wide_limb_rows(host, rows, k);
            w.grid = upload(m.grid.data(), rows);
            w.wide_sum = upload(m.sum.data(), rows);
            w.tail_offset = upload(m.tail_offset.data(), m.tail_offset.size());
            if (!m.tail_value.empty()) {
                w.tail_column = upload(m.tail_column.data(), m.tail_column.size());
                w.tail_value = upload(m.tail_value.data(), m.tail_value.size());
            }
            r.tail_weights += m.tail_value.size();
            r.weight_bytes += size_t(rows) * 9 + m.tail_offset.size() * 4 + m.tail_value.size() * 12;
        } else if constexpr (sizeof(T) == 2) {
            std::vector<int32_t> sums = limb_row_sums(host, rows, k);
            std::vector<int64_t> wide(sums.begin(), sums.end());
            w.wide_sum = upload(wide.data(), rows);
            r.weight_bytes += size_t(rows) * 8;
        }
        if (r.stream) {
            r.stream_bytes = std::max(r.stream_bytes, size_t(count) * 2);
        } else {
            w.limb_planes = allocate<int8_t>(size_t(count) * 2);
            if constexpr (sizeof(T) == 8)
                limb_weights_wide<<<blocks(count),256>>>(raw->ptr, w.grid->ptr, rows, k, w.limb_planes->ptr);
            else if constexpr (sizeof(T) == 2)
                limb_weights<<<blocks(count),256>>>(raw->ptr, count, w.limb_planes->ptr);
            ck(cudaGetLastError());
            ck(cudaDeviceSynchronize());
            r.weight_bytes += size_t(count) * 2;
        }
        ++r.pass_counts[16]; // sixteen plane products size the shared buffers
    }
    if constexpr (sizeof(T) == 2) {
        if (limb_rows && r.q16_state) {
            w.row_sum = upload(limb_row_sums(host, rows, k).data(), rows);
            r.weight_bytes += size_t(rows) * 4;
            if (r.stream) {
                r.stream_bytes = std::max(r.stream_bytes, size_t(count) * 2);
            } else {
                w.limb_planes = allocate<int8_t>(size_t(count) * 2);
                limb_weights<<<blocks(count),256>>>(raw->ptr, count, w.limb_planes->ptr);
                ck(cudaGetLastError());
                ck(cudaDeviceSynchronize());
                r.weight_bytes += size_t(count) * 2;
            }
            ++r.pass_counts[8]; // eight plane products size the shared buffers
        }
    }
    if (with_planes && !limb_rows) {
        w.fold = make_fold(w.plan);
        int q = int(w.plan.channels.size());
        size_t bytes = size_t(count) * q;
        if (r.stream) {
            r.stream_bytes = std::max(r.stream_bytes, bytes);
        } else {
            w.planes = allocate<int8_t>(bytes);
            encode_folded<<<blocks(count),256>>>(raw->ptr, count, w.plan.shift, w.fold, q, w.planes->ptr);
            ck(cudaGetLastError());
            ck(cudaDeviceSynchronize());
            r.weight_bytes += bytes;
        }
        ++r.pass_counts[q];
    }
    if constexpr (sizeof(T) == 2) {
        if (r.words) {
            WordRows m = word_rows(host, rows, k);
            w.words = upload(m.words.data(), m.words.size());
            w.word_offset = upload(m.offset.data(), rows);
            w.word_count = upload(m.count.data(), rows);
            r.weight_bytes += m.words.size() * 4 + size_t(rows) * 5;
        }
    }
    // Word rows replace the int16 codes unless the streamed CRT encode still reads them.
    // The streamed limb planes are built from the word rows themselves.
    bool replaced = w.words && !(r.stream && with_planes && !limb_rows);
    if (!r.compact && !replaced && (!with_planes || r.stream || r.mixed)) {
        w.source.fraction = fraction;
        w.source.storage = std::move(raw);
        r.weight_bytes += size_t(count) * sizeof(T);
    }
    r.weights.push_back(std::move(w));
}

static Parameter global_parameter(Runtime &r, const int64_t *host, size_t count, int fraction) {
    Parameter p;
    if (r.q16_state && fraction > 16)
        throw std::runtime_error("packed globals must be exactly representable in Q16.16");
    with_codes(host, count, fraction, r.q16_weights, [&](auto *values, unsigned bits) {
        p.load(values, count, bits);
        r.global_bytes += count * sizeof(*values);
    });
    return p;
}

static void transformer(Runtime &r, int batch, int pos);

template<class T> static void init_state(State<T> &a, Shape s, int padded) {
    int kv = s.kv_heads * s.head_dim, angles = s.context * s.head_dim / 2;
    for (int sine : {0, 1}) {
        auto &target = sine ? a.sine : a.cosine;
        if constexpr (sizeof(T) == 4) {
            std::vector<int32_t> host(angles);
            std::transform(model_trig(sine), model_trig(sine)+angles, host.begin(), to_q16);
            target = upload(host.data(), angles);
        } else {
            target = upload(model_trig(sine), angles);
        }
    }
    a.keys = allocate<T>(size_t(s.layers) * s.context * kv);
    a.values = allocate<T>(a.keys->n);

    for (auto *b : {&a.hidden, &a.normalized, &a.query, &a.attention, &a.delta})
        *b = allocate<T>(padded * s.dim);
    for (auto *b : {&a.key, &a.value}) *b = allocate<T>(padded * kv);
    for (auto *b : {&a.gate, &a.up}) *b = allocate<T>(padded * s.intermediate);
    // The INT8 GEMM reads padded token rows. They start at zero and never mix with real rows.
    for (auto *b : {&a.normalized, &a.attention, &a.gate}) (*b)->poison(0);
    a.logits = allocate<T>(s.vocab);
}

void gpu_init(Shape s, const std::string &backend, int batch) {
    size_t free_before, total;
    ck(cudaMemGetInfo(&free_before, &total));
    runtime = std::make_unique<Runtime>();
    auto &r = *runtime;
    r.s = s;
    const char *env = std::getenv("INFER_PRECISION");
    std::string precision = env ? env : "";
    r.q16_state = precision == "q16" || precision == "mgwi-q16";
    r.q16_weights = precision == "q16" || precision == "q16w";
    if (env && !r.q16_state && !r.q16_weights) throw std::runtime_error("unknown INFER_PRECISION");
    bool packed = model_embedding_fraction() >= 0;
    if (const char *fast = std::getenv("INFER_FAST")) {
        std::stringstream options(fast);
        for (std::string option; std::getline(options, option, ',');) {
            if (option == "limbs") r.limbs = true;
            else if (precision != "mgwi-q16")
                throw std::runtime_error("without INFER_PRECISION=mgwi-q16, INFER_FAST takes only limbs");
            else if (option == "words") r.words = true;
            else if (option == "cache") r.direct_cache = true;
            else if (option == "tables") {
                r.silu_table = allocate<int32_t>(2 * size_t(table_limit) + 1);
                r.exp_table = allocate<int32_t>(size_t(table_limit) + 1);
                fill_tables<<<blocks(2 * table_limit + 1),256>>>(r.silu_table->ptr, r.exp_table->ptr);
                ck(cudaGetLastError());
            }
            else if (option == "norm") r.fast_norm = true;
            else if (option == "attend") r.fast_attend = s.head_dim == 64;
            else throw std::runtime_error("INFER_FAST takes a comma-separated subset of words,norm,attend,tables,cache,limbs");
        }
        if (const char *threads = std::getenv("INFER_ATTEND_THREADS")) // tuning: decode,prompt
            if (std::sscanf(threads, "%d,%d", &r.attend_decode, &r.attend_prompt) != 2)
                throw std::runtime_error("INFER_ATTEND_THREADS takes DECODE,PROMPT");
        if (const char *warps = std::getenv("INFER_SPLIT_WARPS")) r.split_warps = std::atoi(warps); // tuning
        std::printf("fast words %d norm %d attend %d tables %d cache %d limbs %d\n", r.words, r.fast_norm, r.fast_attend,
                    bool(r.silu_table), r.direct_cache, r.limbs);
    }
    if (precision == "mgwi-q16" && !packed) throw std::runtime_error("mgwi-q16 needs packed int16 weights");
    if (packed && r.q16_weights) throw std::runtime_error("Q16.16 weight conversion needs a wide source");
    if (backend == "compact" && (packed || r.q16_weights))
        throw std::runtime_error("compact coding takes unrounded Q16.48 weights");
    r.stream = backend == "stream-crt" || backend == "stream-mixed";
    r.mixed = backend == "mixed" || backend == "stream-mixed";
    r.crt = backend == "crt" || backend == "stream-crt" || (r.mixed && batch >= 16);
    // Streamed byte limbs are built from the compact codes, so the wide source need not stay.
    r.compact = backend == "compact" || (r.mixed && (!r.stream || r.limbs) && !packed && !r.q16_weights);
    if (r.compact) {
        r.invalid_pack = allocate<int>(1);
        r.invalid_pack->poison(0);
    }
    r.scale = model_attention_scale();
    if (r.crt) {
        ck(cublasCreate(&r.handle));
        ck(cublasSetStream(r.handle, cudaStreamPerThread));
    }
    int padded = pad(batch);
    r.embedding = global_parameter(r, model_embedding(), size_t(s.vocab) * s.dim, model_embedding_fraction());
    for (int layer = 0; layer < s.layers; ++layer) {
        for (int post : {0, 1})
            r.norms.push_back(global_parameter(r, model_norm(layer, post), s.dim, model_norm_fraction(layer, post)));
        for (int i = QUERY; i <= DOWN; ++i) {
            auto dims = matrix_shape(s, Matrix(i));
            int rows = dims.first, k = dims.second;
            with_codes(model_weight(layer, Matrix(i)), size_t(rows)*k, model_projection_fraction(layer, Matrix(i)),
                       r.q16_weights, [&](auto *codes, unsigned fraction) {
                prepare(r, codes, rows, k, fraction, r.crt);
            });
        }
    }
    r.norms.push_back(global_parameter(r, model_norm(s.layers, 0), s.dim, model_norm_fraction(s.layers, 0)));
    with_codes(model_weight(0, HEAD), size_t(s.vocab)*s.dim, model_projection_fraction(0, HEAD),
               r.q16_weights, [&](auto *codes, unsigned fraction) {
        prepare(r, codes, s.vocab, s.dim, fraction, r.crt && !r.mixed);
    });
    if (r.compact) {
        int invalid = 0;
        r.invalid_pack->read(&invalid);
        if (invalid) throw std::runtime_error("a weight is not losslessly representable in compact format");
    }
    r.ids = allocate<int>(batch);
    if (r.q16_state) {
        init_state(r.narrow, s, padded);
        r.host_logits.resize(s.vocab);
    } else {
        init_state(r.wide, s, padded);
    }
    if (r.crt) {
        if (r.stream) r.streamed_weights = allocate<int8_t>(r.stream_bytes);
        int passes = r.pass_counts.rbegin()->first;
        r.input_planes = allocate<int8_t>(size_t(passes) * padded * s.intermediate);
        r.dots = allocate<int32_t>(size_t(passes) * std::max(padded * s.intermediate, 8 * s.vocab));
        if (r.limbs && !r.q16_state) r.transposed = allocate<int64_t>(size_t(padded) * s.intermediate);
    }
    ck(cudaDeviceSynchronize());
    if (const char *graph = std::getenv("INFER_GRAPH")) {
        if (std::string(graph) != "1") throw std::runtime_error("INFER_GRAPH must be 1 when set");
        r.ids->poison(0);
        transformer(r, batch, 0);
        transformer(r, 1, batch);
        ck(cudaDeviceSynchronize());
        // Positions and tensor shapes are fixed, input token IDs stay runtime data.
        for (int pos = 0; pos < s.context; pos += pos ? 1 : batch) {
            cudaGraph_t captured;
            cudaGraphExec_t replay;
            ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            transformer(r, pos ? 1 : batch, pos);
            ck(cudaStreamEndCapture(cudaStreamPerThread, &captured));
            ck(cudaGraphInstantiate(&replay, captured, 0));
            ck(cudaGraphDestroy(captured));
            r.graphs.emplace(pos, replay);
        }
        std::printf("cuda_graphs %zu\n", r.graphs.size());
    }
    std::printf("projections %zu resident_matrix_bytes %zu\n", r.weights.size(), r.weight_bytes);
    std::printf("resident_parameter_bytes %zu streaming_weight_workspace_bytes %zu\n",
                r.weight_bytes + r.global_bytes, r.stream_bytes);
    size_t free_after;
    ck(cudaMemGetInfo(&free_after, &total));
    std::printf("device_setup_delta_bytes %lld\n", (long long)free_before - (long long)free_after);
    for (auto item : r.pass_counts) std::printf("passes %d matrices %d\n", item.first, item.second);
    if (r.limbs && !r.q16_state) std::printf("limb_tail_weights %zu\n", r.tail_weights);
}

template<class Storage>
static void wide_batch(const Storage *w, const int64_t *x, int rows, int k, int batch, uint64_t *out) {
    if (batch == 1) {
        wide_project<1><<<blocks(rows * 32),256>>>(w, x, rows, k, batch, out, nullptr);
    } else {
        int warps = (batch + 3) / 4 * rows;
        wide_project<4><<<blocks(warps * 32),256>>>(w, x, rows, k, batch, out, nullptr);
    }
}

static bool use_residues(const Runtime &r, const Weight &w, int batch) {
    return (w.planes || w.limb_planes || r.stream) && (!r.mixed || batch >= 16);
}

// Q/K/V share an activation, as do the gate/up projections. The greedy
// moduli form a common prefix for every matrix. Encode the longest prefix
// in the group once while the normalized input is live.
template<class T>
static bool encode_group(Runtime &r, int first, int count, const T *x, int batch) {
    const Weight *largest = &r.weights[first];
    if (!use_residues(r, *largest, batch)) return false;
    if constexpr (sizeof(T) == 4) {
        if (largest->row_sum) { // byte limbs: the four activation planes serve every matrix
            int nx = pad(batch)*largest->k;
            limb_inputs<<<blocks(nx),256>>>(x, nx, r.input_planes->ptr);
            return true;
        }
    } else {
        if (largest->wide_sum) { // eight activation planes
            int padded = pad(batch);
            limb_inputs_wide<<<blocks(padded*largest->k),256>>>(x, largest->k, padded, r.input_planes->ptr, r.transposed->ptr);
            return true;
        }
    }
    for (int j = 1; j < count; ++j) {
        const Weight &w = r.weights[first+j];
        if (w.plan.channels.size() > largest->plan.channels.size()) largest = &w;
    }
    int nx = pad(batch)*largest->k;
    encode_folded<<<blocks(nx),256>>>(x, nx, 0, largest->fold, int(largest->plan.channels.size()), r.input_planes->ptr);
    return true;
}

template<class T> static void project(Runtime &r, int id, const T *x, int batch, T *output, bool encoded = false) {
    const Weight &w = r.weights[id];
    int rows = w.rows, k = w.k, count = rows * batch;
    if (use_residues(r, w, batch) && w.wide_sum) {
        if constexpr (sizeof(T) == 8) {
            int padded = pad(batch), nx = k * padded;
            const int8_t *planes = w.limb_planes ? w.limb_planes->ptr : r.streamed_weights->ptr;
            if (!w.limb_planes) {
                int8_t *stream = r.streamed_weights->ptr;
                if (w.compact)
                    limb_weights_wide<<<blocks(rows*k),256>>>(w.compact->ptr, w.grid->ptr, rows, k, stream);
                else w.source.visit([&](auto *raw) {
                    if constexpr (sizeof(*raw) == 8)
                        limb_weights_wide<<<blocks(rows*k),256>>>(raw, w.grid->ptr, rows, k, stream);
                    else if constexpr (sizeof(*raw) == 2) limb_weights<<<blocks(rows*k),256>>>(raw, rows*k, stream);
                });
            }
            if (!encoded) limb_inputs_wide<<<blocks(nx),256>>>(x, k, padded, r.input_planes->ptr, r.transposed->ptr);
            WideLimbs m{w.wide_sum->ptr, w.grid ? w.grid->ptr : nullptr, w.tail_offset ? w.tail_offset->ptr : nullptr,
                        w.tail_column ? w.tail_column->ptr : nullptr, w.tail_value ? w.tail_value->ptr : nullptr};
            limb_project_wide(r.handle, planes, r.input_planes->ptr, m, r.transposed->ptr, rows, k, padded, batch,
                              w.fraction, r.dots->ptr, output);
        }
    } else if (use_residues(r, w, batch) && w.row_sum) {
        if constexpr (sizeof(T) == 4) {
            int padded = pad(batch), nx = k * padded;
            const int8_t *planes = w.limb_planes ? w.limb_planes->ptr : r.streamed_weights->ptr;
            if (!w.limb_planes) {
                int8_t *stream = r.streamed_weights->ptr;
                if (w.words)
                    limb_weights_words<<<blocks(rows*32),256>>>(w.words->ptr, w.word_offset->ptr, w.word_count->ptr, rows, k, stream);
                else w.source.visit([&](auto *raw) {
                    if constexpr (sizeof(*raw) == 2) limb_weights<<<blocks(rows*k),256>>>(raw, rows*k, stream);
                });
            }
            if (!encoded) limb_inputs<<<blocks(nx),256>>>(x, nx, r.input_planes->ptr);
            limb_project(r.handle, planes, r.input_planes->ptr, w.row_sum->ptr, rows, k, padded, batch, w.fraction,
                         r.dots->ptr, output);
        }
    } else if (use_residues(r, w, batch)) {
        int padded = pad(batch), nx = k * padded, stride = rows * padded;
        int passes = int(w.plan.channels.size());
        int8_t *planes = r.stream ? r.streamed_weights->ptr : w.planes->ptr;
        if (r.stream) w.source.visit([&](auto *raw) {
            encode_folded<<<blocks(rows*k),256>>>(raw, rows*k, w.plan.shift, w.fold, passes, planes);
        });
        if (!encoded) encode_folded<<<blocks(nx),256>>>(x, nx, 0, w.fold, passes, r.input_planes->ptr);
        const int alpha = 1, beta = 0;
        ck(cublasGemmStridedBatchedEx(r.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, padded, k,
            &alpha, planes, CUDA_R_8I, k, rows*k, r.input_planes->ptr, CUDA_R_8I, k, nx,
            &beta, r.dots->ptr, CUDA_R_32I, rows, stride, passes, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        Words product = words(w.plan.product);
        if (!product.hi)
            reconstruct_folded<true><<<blocks(count),256>>>(r.dots->ptr, stride, w.fold, passes,
                product, w.plan.shift, count, output, nullptr, w.fraction);
        else
            reconstruct_folded<<<blocks(count),256>>>(r.dots->ptr, stride, w.fold, passes,
                product, w.plan.shift, count, output, nullptr, w.fraction);
    } else if constexpr (sizeof(T) == 4) {
        if (w.words) {
            const uint32_t *words = w.words->ptr, *first = w.word_offset->ptr;
            const uint8_t *count = w.word_count->ptr;
            if (batch == 1) launch_words<1>(r.split_warps, words, first, count, x, rows, k, batch, w.fraction, output);
            else launch_words<4>(r.split_warps, words, first, count, x, rows, k, batch, w.fraction, output);
        } else w.source.visit([&](auto *raw) {
            if constexpr (sizeof(*raw) <= 4) {
                if (batch == 1) direct_q16<1><<<blocks(rows*32),256>>>(raw,x,rows,k,batch,w.fraction,output);
                else direct_q16<4><<<blocks(((batch+3)/4)*rows*32),256>>>(raw,x,rows,k,batch,w.fraction,output);
            } else throw std::runtime_error("Q16.16 state needs narrow weights");
        });
    } else {
        auto *out = reinterpret_cast<uint64_t *>(output);
        if (w.compact) wide_batch(w.compact->ptr, x, rows, k, batch, out);
        else w.source.visit([&](auto *raw) {
            if constexpr (sizeof(*raw) == 8) wide_batch(raw, x, rows, k, batch, out);
            else if (batch == 1)
                narrow_direct<1><<<blocks(rows*32),256>>>(raw, x, rows, k, batch, w.fraction, output);
            else
                narrow_direct<4><<<blocks(((batch+3)/4)*rows*32),256>>>(raw, x, rows, k, batch, w.fraction, output);
        });
    }
    ck(cudaGetLastError());
}

// With delta, the residual x += delta is applied first. norm_q16 does it in the same kernel.
template<class T>
static void normalize(const Runtime &r, const Parameter &p, T *x, int dim, int batch, T *out, const T *delta = nullptr) {
    unsigned left = (sizeof(T)==4 ? 16 : 48)-p.fraction;
    p.visit([&](auto *w) {
        if constexpr (sizeof(T) == 4) {
            if (r.fast_norm) { norm_q16<<<batch,1024>>>(x, delta, w, dim, out, left); return; }
        }
        if (delta) residual<<<blocks(batch*dim),256>>>(x, delta, batch*dim);
        norm<<<batch,128>>>(x, w, dim, out, left);
    });
}

template<class T> static void transformer_layers(Runtime &r, State<T> &a, int batch, int pos) {
    Shape s = r.s;
    int kv = s.kv_heads * s.head_dim, count = batch * s.dim;
    T scale;
    if constexpr (sizeof(T) == 4) scale = to_q16(r.scale); else scale = r.scale;
    r.embedding.visit([&](auto *table) {
        embed<<<blocks(count),256>>>(r.ids->ptr, table, s.dim, batch, a.hidden->ptr, (sizeof(T)==4 ? 16 : 48)-r.embedding.fraction);
    });
    for (int l = 0; l < s.layers; ++l) {
        // The previous layer's MLP output is added to the hidden state by this normalisation.
        normalize(r, r.norms[2*l], a.hidden->ptr, s.dim, batch, a.normalized->ptr, l ? a.delta->ptr : nullptr);
        bool qkv_encoded = encode_group(r, 7*l+QUERY, 3, a.normalized->ptr, batch);
        project(r, 7*l+QUERY, a.normalized->ptr, batch, a.query->ptr, qkv_encoded);
        T *keys = a.keys->ptr + size_t(l) * s.context * kv;
        T *values = a.values->ptr + size_t(l) * s.context * kv;
        T *key = r.direct_cache ? keys+pos*kv : a.key->ptr, *value = r.direct_cache ? values+pos*kv : a.value->ptr;
        project(r, 7*l+KEY, a.normalized->ptr, batch, key, qkv_encoded);
        project(r, 7*l+VALUE, a.normalized->ptr, batch, value, qkv_encoded);
        rotate<<<blocks(count/2),256>>>(a.query->ptr, s.heads, s.head_dim, batch, pos, a.cosine->ptr, a.sine->ptr);
        rotate<<<blocks(batch*kv/2),256>>>(key, s.kv_heads, s.head_dim, batch, pos, a.cosine->ptr, a.sine->ptr);
        if (!r.direct_cache) {
            ck(cudaMemcpyAsync(keys+pos*kv, key, batch*kv*sizeof(T), cudaMemcpyDeviceToDevice));
            ck(cudaMemcpyAsync(values+pos*kv, value, batch*kv*sizeof(T), cudaMemcpyDeviceToDevice));
        }
        bool wide_blocks = false, tabled = false;
        if constexpr (sizeof(T) == 4) {
            if ((wide_blocks = r.fast_attend))
                attend_q16<<<batch*s.heads,batch == 1 ? r.attend_decode : r.attend_prompt,(pos+batch)*sizeof(T)>>>(
                    a.query->ptr, keys, values, s, pos, scale, r.exp_table ? r.exp_table->ptr : nullptr, a.attention->ptr);
        }
        if (!wide_blocks)
            attend<<<batch*s.heads,128,(pos+batch)*sizeof(T)>>>(a.query->ptr, keys, values, s, pos, scale, a.attention->ptr);
        project(r, 7*l+OUTPUT, a.attention->ptr, batch, a.delta->ptr);
        normalize(r, r.norms[2*l+1], a.hidden->ptr, s.dim, batch, a.normalized->ptr, a.delta->ptr);
        bool mlp_encoded = encode_group(r, 7*l+GATE, 2, a.normalized->ptr, batch);
        project(r, 7*l+GATE, a.normalized->ptr, batch, a.gate->ptr, mlp_encoded);
        project(r, 7*l+UP, a.normalized->ptr, batch, a.up->ptr, mlp_encoded);
        if constexpr (sizeof(T) == 4) {
            if ((tabled = bool(r.silu_table)))
                swiglu_table<<<blocks(batch*s.intermediate),256>>>(a.gate->ptr, a.up->ptr, batch*s.intermediate, r.silu_table->ptr);
        }
        if (!tabled)
            swiglu<<<blocks(batch*s.intermediate),256>>>(a.gate->ptr, a.up->ptr, batch*s.intermediate);
        project(r, 7*l+DOWN, a.gate->ptr, batch, a.delta->ptr);
    }
    residual<<<blocks(count),256>>>(a.hidden->ptr, a.delta->ptr, count);
    normalize(r, r.norms.back(), a.hidden->ptr+(batch-1)*s.dim, s.dim, 1, a.normalized->ptr);
    project(r, 7*s.layers, a.normalized->ptr, 1, a.logits->ptr);
}

static void transformer(Runtime &r, int batch, int pos) {
    if (r.q16_state) transformer_layers(r, r.narrow, batch, pos);
    else transformer_layers(r, r.wide, batch, pos);
}

void gpu_forward(const int *tokens, int batch, int pos, int64_t *out) {
    auto &r = *runtime;
    ck(cudaMemcpy(r.ids->ptr, tokens, batch * sizeof(int), cudaMemcpyHostToDevice));
    if (r.graphs.empty()) transformer(r, batch, pos);
    else ck(cudaGraphLaunch(r.graphs.at(pos), cudaStreamPerThread));
    if (r.q16_state) {
        r.narrow.logits->read(r.host_logits.data());
        std::transform(r.host_logits.begin(), r.host_logits.end(), out, widen_q16);
    } else r.wide.logits->read(out);
}

void gpu_close() {
    for (auto &item : runtime->graphs) ck(cudaGraphExecDestroy(item.second));
    if (runtime->handle) ck(cublasDestroy(runtime->handle));
    runtime.reset();
}
