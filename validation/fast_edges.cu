// GPU self-test of the INFER_FAST kernels against the kernels they replace.
//
//   direct_words    against direct_q16 and the host's signed-128 sum, for rows
//                   of every field width, every row split and activations at
//                   the int32 limits;
//   limb_project    against the host's signed-128 sum through cuBLAS, with weight
//                   planes built from int16 codes and from word rows;
//   limb_project_wide  the same for the Q16.48 state against the host's wrapping
//                   128-bit sum: grid and tail weights from the wide source and
//                   from compact codes, and int16 weights;
//   norm_q16        against norm<int32_t>, byte for byte, alone and with the
//                   residual addition folded in;
//   swiglu_table    against swiglu, inside, at the ends of and beyond the table;
//   attend_q16      against attend<int32_t>, byte for byte, with and without the
//                   exponential table, for every block size,
//                   context lengths from 1 to 2047 and magnitudes up to the
//                   int32 limits.
//
// Exit status 0 means every value matched.
#include "gpu_common.cuh"
#include "kernels.cuh"
#include "width.cuh"
#include <random>

static std::mt19937_64 rng(20261204);
static int32_t draw(int bits) { // uniform in [-2^bits, 2^bits), bits <= 31
    int64_t top = int64_t(1) << bits;
    return int32_t(std::uniform_int_distribution<int64_t>(-top, top - 1)(rng));
}

static long check_words() {
    constexpr int rows = 34, k = 160, batch = 5, count = rows * batch;
    constexpr unsigned fraction = 12;
    std::vector<int16_t> weights(rows * k);
    std::vector<int32_t> inputs(batch * k);
    const int32_t extremes[] = {INT32_MAX, INT32_MIN, 0, 1, -1, 65536, -65537, INT32_MAX / 3};
    for (int row = 0; row < rows; ++row) {
        int bits = row / 2 % 16 + 1; // every width from 1 to 16
        int low = -(1 << (bits - 1)), high = (1 << (bits - 1)) - 1;
        for (int j = 0; j < k; ++j)
            weights[row * k + j] =
                int16_t(j % 7 == 0 ? high : j % 5 == 0 ? low : low + (row * 967 + j * 531) % (high - low + 1));
    }
    for (int t = 0; t < batch; ++t)
        for (int j = 0; j < k; ++j)
            inputs[t * k + j] = t == 0 ? INT32_MAX : t == 1 ? INT32_MIN : extremes[(j + t) % 8];
    auto w = upload(weights.data(), weights.size());
    auto x = upload(inputs.data(), inputs.size());
    auto plain = allocate<int32_t>(count);
    auto sliced = allocate<int32_t>(count), sliced_one = allocate<int32_t>(count);
    WordRows lanes = word_rows(weights.data(), rows, k);
    auto lane_words = upload(lanes.words.data(), lanes.words.size());
    auto lane_offset = upload(lanes.offset.data(), rows);
    auto lane_count = upload(lanes.count.data(), rows);
    int grid = blocks(((batch + 3) / 4) * rows * 32);
    // every split: launch_words picks it from the warp budget (rows * split * 2 <= budget)
    auto part = allocate<int32_t>(count);
    for (int budget : {1, 2 * rows, 4 * rows, 8 * rows, 16 * rows}) {
        launch_words<4>(budget, lane_words->ptr, lane_offset->ptr, lane_count->ptr, x->ptr, rows, k, batch, fraction,
                        budget == 1 ? sliced->ptr : part->ptr);
        for (int t = 0; t < batch; ++t)
            launch_words<1>(budget, lane_words->ptr, lane_offset->ptr, lane_count->ptr, x->ptr + t * k, rows, k, 1,
                            fraction, sliced_one->ptr + t * rows);
        ck(cudaGetLastError());
        std::vector<int32_t> u(count), v(count), z(count);
        sliced->read(u.data());
        (budget == 1 ? sliced : part)->read(v.data());
        sliced_one->read(z.data());
        if (u != v || u != z)
            throw std::runtime_error("a split word-row projection disagrees with the unsplit one");
    }
    direct_q16<4><<<grid, 256>>>(w->ptr, x->ptr, rows, k, batch, fraction, plain->ptr);
    ck(cudaGetLastError());
    std::vector<int32_t> c(count), d(count), e(count);
    plain->read(c.data());
    sliced->read(d.data());
    sliced_one->read(e.data());
    for (int i = 0; i < count; ++i) {
        __int128 full = 0;
        for (int j = 0; j < k; ++j)
            full += __int128(weights[(i % rows) * k + j]) * inputs[(i / rows) * k + j];
        int32_t expected = clamp_q16(full >> fraction);
        if (c[i] != expected || d[i] != expected || e[i] != expected)
            throw std::runtime_error("word-row projection disagrees with the host full sum");
    }
    return count;
}

// The byte-limb projection through cuBLAS against the host's signed-128 sum, with
// the weight planes built from int16 codes and from word rows.
static long check_limbs() {
    constexpr int rows = 36, k = 160, batch = 5, padded = 8, count = rows * batch;
    constexpr unsigned fraction = 12;
    std::vector<int16_t> weights(rows * k);
    std::vector<int32_t> inputs(padded * k, 0);
    const int32_t extremes[] = {INT32_MAX, INT32_MIN, 0, 1, -1, 65536, -65537, INT32_MAX / 3};
    for (int row = 0; row < rows; ++row) {
        int bits = row / 2 % 16 + 1;
        int low = -(1 << (bits - 1)), high = std::min((1 << (bits - 1)) - 1, 32639); // the limb limit
        for (int j = 0; j < k; ++j)
            weights[row * k + j] =
                int16_t(j % 7 == 0 ? high : j % 5 == 0 ? low : low + (row * 967 + j * 531) % (high - low + 1));
    }
    for (int t = 0; t < batch; ++t)
        for (int j = 0; j < k; ++j)
            inputs[t * k + j] = t == 0 ? INT32_MAX : t == 1 ? INT32_MIN : extremes[(j + t) % 8];
    cublasHandle_t handle;
    ck(cublasCreate(&handle));
    auto w = upload(weights.data(), weights.size());
    auto x = upload(inputs.data(), inputs.size());
    WordRows lanes = word_rows(weights.data(), rows, k);
    auto lane_words = upload(lanes.words.data(), lanes.words.size());
    auto lane_offset = upload(lanes.offset.data(), rows);
    auto lane_count = upload(lanes.count.data(), rows);
    auto row_sum = upload(limb_row_sums(weights.data(), rows, k).data(), rows);
    auto planes = allocate<int8_t>(2 * rows * k), from_words = allocate<int8_t>(2 * rows * k);
    auto digits = allocate<int8_t>(4 * padded * k);
    auto dots = allocate<int32_t>(8 * rows * padded);
    auto out = allocate<int32_t>(count), out_words = allocate<int32_t>(count);
    limb_weights<<<blocks(rows * k), 256>>>(w->ptr, rows * k, planes->ptr);
    limb_weights_words<<<blocks(rows * 32), 256>>>(lane_words->ptr, lane_offset->ptr, lane_count->ptr, rows, k,
                                                   from_words->ptr);
    limb_inputs<<<blocks(padded * k), 256>>>(x->ptr, padded * k, digits->ptr);
    limb_project(handle, planes->ptr, digits->ptr, row_sum->ptr, rows, k, padded, batch, fraction, dots->ptr, out->ptr);
    limb_project(handle, from_words->ptr, digits->ptr, row_sum->ptr, rows, k, padded, batch, fraction, dots->ptr,
                 out_words->ptr);
    ck(cudaGetLastError());
    std::vector<int32_t> a(count), b(count);
    out->read(a.data());
    out_words->read(b.data());
    ck(cublasDestroy(handle));
    for (int i = 0; i < count; ++i) {
        __int128 full = 0;
        for (int j = 0; j < k; ++j)
            full += __int128(weights[(i % rows) * k + j]) * inputs[(i / rows) * k + j];
        int32_t expected = clamp_q16(full >> fraction);
        if (a[i] != expected || b[i] != expected)
            throw std::runtime_error("byte-limb projection disagrees with the host full sum");
    }
    return count;
}

// The Q16.48 byte-limb projection against the host's wrapping 128-bit sum: weights on a
// row grid, weights in the tail, weights at the limits of the two-byte plane, the compact
// codes as the source, and int16 weights with their own fraction.
static long check_wide_limbs() {
    constexpr int rows = 40, k = 160, batch = 5, padded = 8, count = rows * batch;
    std::vector<int64_t> weights(rows * k), inputs(padded * k, 0);
    std::vector<int16_t> narrow(rows * k);
    bool compactable = true;
    for (int row = 0; row < rows; ++row)
        for (int j = 0; j < k; ++j) {
            uint64_t mix = uint64_t(row * 7919 + j * 104729 + 13) * 0x9e3779b97f4a7c15ull;
            int64_t value;
            if (row % 8 == 5) { // every weight in the tail
                value = int64_t(mix);
            } else if (row % 8 == 6) { // the limits of the two-byte plane on a common grid
                const int64_t edge[] = {32639, -32768, 32640, -32769, 1, -1, 0, 255};
                value = edge[(j + row) % 8] * (int64_t(1) << (row % 40));
            } else if (row % 8 == 7) {
                const int64_t edge[] = {INT64_MAX, INT64_MIN, 0, 1, -1, int64_t(1) << 62};
                value = edge[(j + row) % 6];
            } else { // a bf16 significand at an exponent that wanders by more than eight binades in some rows
                int span = row % 4 == 3 ? 14 : row % 4 + 3, exponent = 20 + row % 9 + int(mix >> 40) % span;
                value = int64_t(128 + (mix >> 20) % 128) << exponent;
                if (mix >> 63)
                    value = -value;
            }
            weights[row * k + j] = value;
            narrow[row * k + j] = int16_t(std::min<int64_t>(int16_t(mix >> 11), 32639));
            uint64_t magnitude = value < 0 ? uint64_t(0) - uint64_t(value) : uint64_t(value);
            compactable &= !magnitude || 64 - __builtin_clzll(magnitude) - __builtin_ctzll(magnitude) <= 8;
        }
    const int64_t extremes[] = {INT64_MAX, INT64_MIN, 0, 1, -1, int64_t(1) << 48, -(int64_t(1) << 48) - 1, INT64_MAX / 3};
    for (int t = 0; t < batch; ++t)
        for (int j = 0; j < k; ++j) {
            uint64_t mix = uint64_t(t * 31 + j * 17 + 5) * 0xd6e8feb86659fd93ull;
            inputs[t * k + j] = t == 0 ? INT64_MAX : t == 1 ? INT64_MIN : t == 2 ? extremes[(j + t) % 8]
                              : t == 3 ? int64_t(mix) : int64_t(mix) >> 20;
        }
    if (compactable)
        throw std::runtime_error("the fixture needs weights outside the compact format");
    cublasHandle_t handle;
    ck(cublasCreate(&handle));
    auto x = upload(inputs.data(), inputs.size());
    auto digits = allocate<int8_t>(8 * padded * k);
    auto by_column = allocate<int64_t>(padded * k);
    auto planes = allocate<int8_t>(2 * rows * k);
    auto dots = allocate<int32_t>(16 * rows * padded);
    auto out = allocate<int64_t>(count);
    limb_inputs_wide<<<blocks(padded * k), 256>>>(x->ptr, k, padded, digits->ptr, by_column->ptr);
    std::vector<int64_t> got(count);
    long compared = 0, tail = 0;
    auto expect = [&](auto weight, unsigned fraction, const char *what) {
        out->read(got.data());
        for (int i = 0; i < count; ++i) {
            unsigned __int128 full = 0;
            for (int j = 0; j < k; ++j)
                full += (unsigned __int128)((__int128)weight((i % rows) * k + j) * inputs[(i / rows) * k + j]);
            if (got[i] != int64_t(uint64_t(full >> fraction)))
                throw std::runtime_error(std::string("Q16.48 byte limbs disagree with the host sum: ") + what);
        }
        compared += count;
    };
    // Q16.48 weights from the wide source, then from compact codes where the format holds them.
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<int64_t> w = weights;
        std::vector<uint16_t> codes(rows * k);
        if (pass)
            for (auto &value : w) { // round each weight to the compact format: 8 significant bits
                uint64_t magnitude = value < 0 ? uint64_t(0) - uint64_t(value) : uint64_t(value);
                int shift = std::max(0, 64 - (magnitude ? __builtin_clzll(magnitude) : 64) - 8);
                uint64_t kept = magnitude >> shift << shift;
                codes[&value - w.data()] = uint16_t(magnitude >> shift) | uint16_t(shift << 8) | uint16_t(value < 0 ? 0x8000 : 0);
                value = value < 0 ? int64_t(uint64_t(0) - kept) : int64_t(kept);
            }
        WideLimbRows m = wide_limb_rows(w.data(), rows, k);
        tail += long(m.tail_value.size());
        auto grid = upload(m.grid.data(), rows);
        auto sum = upload(m.sum.data(), rows);
        auto offset = upload(m.tail_offset.data(), m.tail_offset.size());
        auto column = upload(m.tail_column.data(), m.tail_column.size());
        auto value = upload(m.tail_value.data(), m.tail_value.size());
        if (pass) {
            auto source = upload(codes.data(), codes.size());
            limb_weights_wide<<<blocks(rows * k), 256>>>(source->ptr, grid->ptr, rows, k, planes->ptr);
            ck(cudaDeviceSynchronize());
        } else {
            auto source = upload(w.data(), w.size());
            limb_weights_wide<<<blocks(rows * k), 256>>>(source->ptr, grid->ptr, rows, k, planes->ptr);
            ck(cudaDeviceSynchronize());
        }
        limb_project_wide(handle, planes->ptr, digits->ptr, {sum->ptr, grid->ptr, offset->ptr, column->ptr, value->ptr},
                          by_column->ptr, rows, k, padded, batch, 48, dots->ptr, out->ptr);
        ck(cudaGetLastError());
        expect([&](int i) { return w[i]; }, 48, pass ? "compact source" : "wide source");
    }
    if (!tail)
        throw std::runtime_error("the fixture put no weight in the tail");
    // int16 weights are their own plane: no grid and no tail.
    std::vector<int32_t> sums = limb_row_sums(narrow.data(), rows, k);
    std::vector<int64_t> wide_sums(sums.begin(), sums.end());
    auto source = upload(narrow.data(), narrow.size());
    auto sum = upload(wide_sums.data(), rows);
    limb_weights<<<blocks(rows * k), 256>>>(source->ptr, rows * k, planes->ptr);
    limb_project_wide(handle, planes->ptr, digits->ptr, {sum->ptr, nullptr, nullptr, nullptr, nullptr}, nullptr, rows, k,
                      padded, batch, 12, dots->ptr, out->ptr);
    ck(cudaGetLastError());
    expect([&](int i) { return narrow[i]; }, 12, "int16 weights");
    ck(cublasDestroy(handle));
    return compared;
}

static long check_norm() {
    constexpr int dim = 2048, batch = 9;
    const int magnitudes[batch] = {0, 4, 12, 16, 20, 24, 28, 31, 31};
    std::vector<int32_t> x(batch * dim);
    std::vector<int16_t> weight(dim);
    for (auto &v : weight) v = int16_t(draw(15));
    for (int t = 0; t < batch; ++t)
        for (int d = 0; d < dim; ++d)
            x[t * dim + d] = t == 0 ? 0 : t == 8 ? (d % 2 ? INT32_MAX : INT32_MIN) : draw(magnitudes[t]);
    auto in = upload(x.data(), x.size());
    auto w = upload(weight.data(), weight.size());
    auto slow = allocate<int32_t>(x.size()), fast = allocate<int32_t>(x.size());
    norm<<<batch, 128>>>(in->ptr, w->ptr, dim, slow->ptr, 5u);
    norm_q16<<<batch, 1024>>>(in->ptr, nullptr, w->ptr, dim, fast->ptr, 5u);
    ck(cudaGetLastError());
    std::vector<int32_t> a(x.size()), b(x.size());
    slow->read(a.data());
    fast->read(b.data());
    if (a != b)
        throw std::runtime_error("norm_q16 disagrees with norm");
    // The residual folded into norm_q16 against residual followed by norm, on outputs and updated inputs.
    std::vector<int32_t> step(x.size());
    for (size_t i = 0; i < step.size(); ++i)
        step[i] = i % 3 ? draw(31) : draw(10);
    auto delta = upload(step.data(), step.size());
    auto in2 = upload(x.data(), x.size());
    residual<<<blocks(int(x.size())), 256>>>(in->ptr, delta->ptr, int(x.size()));
    norm<<<batch, 128>>>(in->ptr, w->ptr, dim, slow->ptr, 5u);
    norm_q16<<<batch, 1024>>>(in2->ptr, delta->ptr, w->ptr, dim, fast->ptr, 5u);
    ck(cudaGetLastError());
    std::vector<int32_t> c(x.size()), d(x.size());
    slow->read(a.data());
    fast->read(b.data());
    in->read(c.data());
    in2->read(d.data());
    if (a != b || c != d)
        throw std::runtime_error("norm_q16 with a residual disagrees with residual and norm");
    return 2 * long(x.size());
}

// SwiGLU through the table against swiglu, for arguments inside, at the ends of and beyond the table.
static long check_swiglu(const int32_t *silu) {
    std::vector<int32_t> gate, up;
    for (int bits : {8, 14, 18, 20, 22, 31})
        for (int i = 0; i < 20000; ++i) {
            gate.push_back(draw(bits));
            up.push_back(draw(i % 2 ? 31 : 18));
        }
    for (int edge : {0, 1, -1, table_limit - 1, table_limit, table_limit + 1, -table_limit + 1, -table_limit,
                     -table_limit - 1, INT32_MAX, INT32_MIN}) {
        gate.push_back(edge);
        up.push_back(draw(31));
    }
    int count = int(gate.size());
    auto slow = upload(gate.data(), gate.size()), fast = upload(gate.data(), gate.size());
    auto other = upload(up.data(), up.size());
    swiglu<<<blocks(count), 256>>>(slow->ptr, other->ptr, count);
    swiglu_table<<<blocks(count), 256>>>(fast->ptr, other->ptr, count, silu);
    ck(cudaGetLastError());
    std::vector<int32_t> a(count), b(count);
    slow->read(a.data());
    fast->read(b.data());
    if (a != b)
        throw std::runtime_error("swiglu_table disagrees with swiglu");
    return count;
}

static long check_attend(const int32_t *exponential) {
    const Shape shape{2048, 32, 4, 64, 1, 5632, 32000, 2048};
    const int kv = shape.kv_heads * shape.head_dim, batch = 3;
    long checked = 0;
    for (int pos : {0, 1, 6, 63, 96, 255, 300, 1023, 2045}) {
        for (int bits : {12, 20, 26, 31}) {
            std::vector<int32_t> q(batch * shape.dim), keys(size_t(pos + batch) * kv), values(keys.size());
            for (auto &v : q) v = draw(bits);
            for (auto &v : keys) v = draw(bits);
            for (auto &v : values) v = draw(31);
            auto dq = upload(q.data(), q.size());
            auto dk = upload(keys.data(), keys.size());
            auto dv = upload(values.data(), values.size());
            auto slow = allocate<int32_t>(q.size()), fast = allocate<int32_t>(q.size());
            int32_t scale = 8192; // 1/sqrt(64) in Q16.16
            size_t shared = size_t(pos + batch) * sizeof(int32_t);
            attend<<<batch * shape.heads, 128, shared>>>(dq->ptr, dk->ptr, dv->ptr, shape, pos, scale, slow->ptr);
            std::vector<int32_t> a(q.size()), b(q.size());
            slow->read(a.data());
            for (int threads : {128, 256, 512, 1024}) {
                for (const int32_t *table : {static_cast<const int32_t *>(nullptr), static_cast<const int32_t *>(exponential)}) {
                    attend_q16<<<batch * shape.heads, threads, shared>>>(dq->ptr, dk->ptr, dv->ptr, shape, pos, scale, table,
                                                                         fast->ptr);
                    ck(cudaGetLastError());
                    fast->read(b.data());
                    if (a != b)
                        throw std::runtime_error("attend_q16 disagrees with attend");
                    checked += long(q.size());
                }
            }
        }
    }
    return checked;
}

int main() {
    try {
        auto silu = allocate<int32_t>(2 * size_t(table_limit) + 1), exponential = allocate<int32_t>(size_t(table_limit) + 1);
        fill_tables<<<blocks(2 * table_limit + 1), 256>>>(silu->ptr, exponential->ptr);
        ck(cudaGetLastError());
        long packed = check_words(), normed = check_norm(), attended = check_attend(exponential->ptr);
        long activated = check_swiglu(silu->ptr), limbed = check_limbs(), wide_limbed = check_wide_limbs();
        std::printf("%ld word-row dots matched direct_q16 and the host sum at every row split\n", packed);
        std::printf("%ld byte-limb dots through cuBLAS matched the host sum\n", 2 * limbed);
        std::printf("%ld Q16.48 byte-limb dots through cuBLAS matched the host's wrapping 128-bit sum\n", wide_limbed);
        std::printf("%ld norm_q16, %ld attend_q16 and %ld swiglu_table outputs matched the kernels they replace\n", normed,
                    attended, activated);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
