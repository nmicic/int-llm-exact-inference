#include "gpu_common.cuh"
#include <chrono>
#ifdef CRT_FOLDED
#include "gpu_folded.cuh"
#endif

struct Timer {
    cudaEvent_t a, b;
    Timer() { ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b)); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    template<class F> double time(F run) {
        ck(cudaEventRecord(a));
        run();
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

__global__ void encode_planes(const int64_t *src, int count, unsigned shift,
                              const Channel *channels, int passes, int8_t *planes) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count*passes) return;
    unsigned c = unsigned(i)/unsigned(count);
    planes[i] = encode(src[i-c*count], shift, channels[c].m);
}

__global__ void reconstruct(const int32_t *dots, int stride, const Channel *channels, int passes,
                            Words product, unsigned shift, int count, uint64_t *out, Words *raw) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    Words r{0,0};
    for (int c = 0; c < passes; ++c) r = join(r, dots[c*stride+i], channels[c]);
    Words sum = restore(r, product, shift);
    out[i] = q48(sum);
    if (raw) raw[i] = sum;
}

static void benchmark(const Fixture &f, int reps, const std::vector<int> &batches) {
    int device = 0, runtime = 0, driver = 0;
    ck(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device));
    ck(cudaRuntimeGetVersion(&runtime)); ck(cudaDriverGetVersion(&driver));
    cublasHandle_t handle;
    ck(cublasCreate(&handle));
    int version = 0;
    ck(cublasGetVersion(handle, &version));
    auto plan = make_plan(f, Bound::shifted_l1);
    int q = int(plan.channels.size()), nw = int(f.w.size());
    Device<int64_t> w(nw); w.upload(f.w.data());
#ifdef CRT_FOLDED
    Fold fold = make_fold(plan);
#else
    Device<Channel> channels(q); channels.upload(plan.channels.data());
#endif
    Device<int8_t> wp(size_t(nw)*q);
    Timer timer;
    auto pack = [&] {
#ifdef CRT_FOLDED
        encode_folded<<<blocks(nw),256>>>(w.ptr, nw, plan.shift, fold, q, wp.ptr);
#else
        encode_planes<<<blocks(nw*q),256>>>(w.ptr, nw, plan.shift, channels.ptr, q, wp.ptr);
#endif
        ck(cudaGetLastError());
    };
    // Report first weight encoding separately. Its cost is amortized across calls.
    double pack_ms = timer.time(pack);
    std::printf("GPU %s sm_%d%d runtime=%d driver=%d cuBLAS=%d\n", prop.name, prop.major, prop.minor,
                runtime, driver, version);
    std::printf("%d passes; first on-device weight pack %.3f ms; packed %zu B vs Q48 %zu B\n",
                q, pack_ms, wp.n, w.n*sizeof(int64_t));
    const char *burst_arg = std::getenv("CRT_BURST");
    int burst = burst_arg ? positive_arg(burst_arg, 100000) : 0;
    if (burst) {
        double warm_pack = 0;
        for (int i = 1; i < 5; ++i) warm_pack = timer.time(pack);
        std::printf("fifth weight pack %.3f us\n", 1000 * warm_pack);
    }
    std::puts("M padded reps wide1_us wide4_us CRT_us bestwide/CRT encode_us GEMM_us restore_us verified_outputs");
    auto samples = sample_file("batch,rep,wide1_us,wide4_us,crt_us,encode_us,gemm_us,restore_us");
    for (int batch : batches) {
        int padded = ((batch+7)/8)*8;
        int nx = padded*f.k, stride = padded*f.rows, nout = batch*f.rows;
        auto host_x = batch_inputs(f, batch);
        host_x.resize(nx, 0);
        Device<int64_t> x(nx); x.upload(host_x.data());
        Device<int8_t> xp(size_t(q)*nx);
        Device<int32_t> dots(size_t(q)*stride);
        Device<uint64_t> y(nout);
        Device<Words> raw(nout);
        std::vector<uint64_t> host_y(nout);
        std::vector<Words> host_raw(nout);
        const int32_t alpha = 1, beta = 0;
        auto encode_x = [&] {
#ifdef CRT_FOLDED
            encode_folded<<<blocks(nx),256>>>(x.ptr, nx, 0, fold, q, xp.ptr);
#else
            encode_planes<<<blocks(nx*q),256>>>(x.ptr, nx, 0, channels.ptr, q, xp.ptr);
#endif
            ck(cudaGetLastError());
        };
        auto multiply = [&] {
            // Each packed row is contiguous in K. Column-major BLAS views the
            // weights as K x rows and activations as K x padded tokens.
            ck(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                   f.rows, padded, f.k, &alpha, wp.ptr, CUDA_R_8I, f.k, nw,
                   xp.ptr, CUDA_R_8I, f.k, nx, &beta, dots.ptr, CUDA_R_32I, f.rows, stride,
                   q, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        };
        auto finish = [&](Words *raw_out) {
#ifdef CRT_FOLDED
            reconstruct_folded<<<blocks(nout),256>>>(dots.ptr, stride, fold, q, words(plan.product),
#else
            reconstruct<<<blocks(nout),256>>>(dots.ptr, stride, channels.ptr, q, words(plan.product),
#endif
                                               plan.shift, nout, y.ptr, raw_out);
            ck(cudaGetLastError());
        };
        auto modular = [&](Words *raw_out) { encode_x(); multiply(); finish(raw_out); };
        auto direct1 = [&](Words *raw_out) {
            wide_project<1><<<blocks(nout*32),256>>>(w.ptr, x.ptr, f.rows, f.k, batch, y.ptr, raw_out);
            ck(cudaGetLastError());
        };
        auto direct4 = [&](Words *raw_out) {
            int warps = ((batch+3)/4)*f.rows;
            wide_project<4><<<blocks(warps*32),256>>>(w.ptr, x.ptr, f.rows, f.k, batch, y.ptr, raw_out);
            ck(cudaGetLastError());
        };
        auto gate = [&](auto &run, int byte) {
            y.poison(byte); raw.poison(byte);
            run(raw.ptr);
            y.read(host_y.data()); raw.read(host_raw.data());
            check_outputs(f, batch, host_y, &host_raw);
        };
        gate(direct1, 0x5a); gate(direct4, 0x3c); gate(modular, 0xa5);
        auto sample = [&](auto &run, int byte) {
            y.poison(byte);
            double us = 1000 * timer.time([&] { run(nullptr); });
            y.read(host_y.data()); check_outputs(f, batch, host_y);
            return us;
        };
        sample(direct1, 0x5a); sample(direct4, 0x3c); sample(modular, 0xa5);
        const int order[6][3] = {{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
        std::vector<double> one, four, crt_times;
        for (int n = 0; n < reps; ++n) {
            for (int lane : order[n%6]) {
                if (lane == 0) one.push_back(sample(direct1, 0x5a));
                if (lane == 1) four.push_back(sample(direct4, 0x3c));
                if (lane == 2) crt_times.push_back(sample(modular, 0xa5));
            }
        }
        // Separate stage observations fence between kernels. The main CRT
        // samples above issue all three stages consecutively in one stream.
        std::vector<double> enc, gemm, rec;
        for (int n = 0; n < reps; ++n) {
            y.poison(0xa5);
            enc.push_back(1000 * timer.time(encode_x));
            gemm.push_back(1000 * timer.time(multiply));
            rec.push_back(1000 * timer.time([&] { finish(nullptr); }));
            y.read(host_y.data()); check_outputs(f, batch, host_y);
        }
        if (samples.is_open()) {
            for (int n = 0; n < reps; ++n)
                samples << batch << ',' << n+1 << ',' << one[n] << ',' << four[n] << ',' << crt_times[n]
                        << ',' << enc[n] << ',' << gemm[n] << ',' << rec[n] << '\n';
            samples.flush();
        }
        double a = median(one), b = median(four), c = median(crt_times);
        std::printf("%d %d %d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %d\n",
                    batch, padded, reps, a, b, c, std::min(a,b)/c, median(enc), median(gemm), median(rec), nout);
        if (burst) {
            auto sustained = [&](auto &run, int byte) {
                y.poison(byte);
                ck(cudaDeviceSynchronize());
                auto start = std::chrono::steady_clock::now();
                for (int j = 0; j < burst; ++j) run(nullptr);
                ck(cudaDeviceSynchronize());
                auto stop = std::chrono::steady_clock::now();
                y.read(host_y.data()); check_outputs(f, batch, host_y);
                return std::chrono::duration<double, std::micro>(stop-start).count() / burst;
            };
            std::vector<double> wall[3];
            for (int round = 0; round < reps; ++round) {
                for (int lane : order[round % 6]) {
                    if (lane == 0) wall[0].push_back(sustained(direct1, 0x5a));
                    if (lane == 1) wall[1].push_back(sustained(direct4, 0x3c));
                    if (lane == 2) wall[2].push_back(sustained(modular, 0xa5));
                }
            }
            double wide = std::min(median(wall[0]), median(wall[1]));
            std::printf("sustained M=%d calls=%d direct_us=%.3f crt_us=%.3f ratio=%.3f\n",
                        batch, burst, wide, median(wall[2]), wide / median(wall[2]));
        }
    }
    ck(cublasDestroy(handle));
}

int main(int argc, char **argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: gpu FIXTURE [REPS [M ...]]");
        auto f = load_fixture(argv[1]);
        std::vector<int> batches;
        for (int i = 3; i < argc; ++i) batches.push_back(positive_arg(argv[i],512));
        if (batches.empty()) batches = {1,6,32,128};
        benchmark(f, argc > 2 ? positive_arg(argv[2],1000) : 9, batches);
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
