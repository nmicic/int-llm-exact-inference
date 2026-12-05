// The last prompt logit vector emits the first token. Each decode step consumes
// that token, advances the KV cache once and emits the next token.
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef INFERENCE_WIDE_DIGITS
extern "C" void wide_digits_init(Shape, int, int);
extern "C" void wide_digits_forward(const int *, int, int, int64_t *);
#endif
#ifdef INFERENCE_Q16_REFERENCE
void q16_reference_init(Shape);
void q16_reference(const int *, int, int, int64_t *);
#endif
#ifdef INFERENCE_Q16_FAST
void q16_fast_init(Shape);
void q16_fast(const int *, int, int, int64_t *);
#endif
#ifdef INFERENCE_OMP
void parallel_init(Shape, bool);
#endif
#ifdef INFERENCE_CUDA
void gpu_init(Shape shape, const std::string &backend, int batch);
void gpu_forward(const int *tokens, int batch, int pos, int64_t *out);
void gpu_close();
#endif

static double now() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
static int number(const char *s, int max) {
    size_t end = 0;
    int v = std::stoi(s, &end);
    if (s[end] || v < 1 || v > max) throw std::runtime_error("invalid positive argument");
    return v;
}

int main(int argc, char **argv) {
    try {
        if (argc != 7 && argc != 8) throw std::runtime_error(
            "usage: infer MGW_OR_MODEL_DIR upstream|cpu-digits|cpu-digits-serial|q16-ref|q16-fast|cpu-wide|cpu-crt|direct|compact|crt|stream-crt|stream-mixed|mixed PROMPT.ids DECODE_STEPS REPS WARMUPS [LOGITS.bin]");
        std::string backend = argv[2];
        bool cpu = backend == "upstream";
#ifdef INFERENCE_WIDE_DIGITS
        bool digits = backend == "cpu-digits" || backend == "cpu-digits-serial";
        cpu = cpu || digits;
#endif
#ifdef INFERENCE_Q16_REFERENCE
        bool q16 = backend == "q16-ref";
        cpu = cpu || q16;
#endif
#ifdef INFERENCE_Q16_FAST
        bool fast = backend == "q16-fast";
        cpu = cpu || fast;
#endif
#ifdef INFERENCE_OMP
        bool threaded = backend == "cpu-wide" || backend == "cpu-crt";
        cpu = cpu || threaded;
#endif
        if (!cpu && backend != "direct" && backend != "crt" && backend != "compact" && backend != "mixed" && backend != "stream-crt" && backend != "stream-mixed") throw std::runtime_error("unknown backend");
#ifndef INFERENCE_CUDA
        if (!cpu) throw std::runtime_error("build the CUDA runner to select GPU projections");
#endif
        std::ifstream input(argv[3]);
        std::vector<int> prompt;
        int token;
        while (input >> token) {
            if (token < 0 || token >= 32000) throw std::runtime_error("invalid token ID");
            prompt.push_back(token);
        }
        if (!input.eof() || prompt.empty() || prompt.size() > 2048) throw std::runtime_error("invalid prompt");
        int steps = number(argv[4], 2048), reps = number(argv[5], 1000);
        int warm = std::string(argv[6]) == "0" ? 0 : number(argv[6], 100);
        std::vector<int> teacher;
        if (const char *path = std::getenv("INFER_TEACHER_IDS")) {
            std::ifstream targets(path);
            int next;
            while (targets >> next) {
                if (next < 0 || next >= 32000) throw std::runtime_error("invalid teacher token");
                teacher.push_back(next);
            }
            if (!targets.eof() || int(teacher.size()) != steps)
                throw std::runtime_error("teacher file must contain one token per decode step");
        }
        int batch = int(prompt.size());
        double start = now();
        Shape shape = model_open(argv[1], batch + steps);
        std::printf("host_setup_ms %.3f\n", now() - start);
#ifdef INFERENCE_OMP
        if (threaded) parallel_init(shape, backend == "cpu-crt");
#endif
#ifdef INFERENCE_CUDA
        if (!cpu) gpu_init(shape, backend, batch);
#endif
#ifdef INFERENCE_Q16_REFERENCE
        if (q16) q16_reference_init(shape);
#endif
#ifdef INFERENCE_Q16_FAST
        if (fast) q16_fast_init(shape);
#endif
#ifdef INFERENCE_WIDE_DIGITS
        if (digits) wide_digits_init(shape, batch, backend == "cpu-digits-serial");
#endif
        std::printf("setup_ms %.3f\n", now() - start);
        auto forward = model_reference;
#ifdef INFERENCE_WIDE_DIGITS
        if (digits) forward = wide_digits_forward;
#endif
#ifdef INFERENCE_Q16_REFERENCE
        if (q16) forward = q16_reference;
#endif
#ifdef INFERENCE_Q16_FAST
        if (fast) forward = q16_fast;
#endif
#ifdef INFERENCE_CUDA
        if (!cpu) forward = gpu_forward;
#endif
        std::vector<int64_t> logits(size_t(steps + 1) * shape.vocab), first;
        std::vector<int> ids(steps + 1);
        for (int rep = -warm; rep < reps; ++rep) {
            start = now();
            forward(prompt.data(), batch, 0, logits.data());
            ids[0] = int(std::max_element(logits.begin(), logits.begin() + shape.vocab) - logits.begin());
            double ready = now();
            for (int i = 0; i < steps; ++i) {
                int64_t *out = logits.data() + size_t(i + 1) * shape.vocab;
                forward(teacher.empty() ? &ids[i] : &teacher[i], 1, batch + i, out);
                ids[i + 1] = int(std::max_element(out, out + shape.vocab) - out);
            }
            double done = now();
            if (rep >= 0)
                std::printf("sample %d prefill_ms %.6f decode_ms %.6f steps %d\n", rep + 1, ready - start, done - ready, steps);
            if (first.empty()) first = logits;
            else if (first != logits) throw std::runtime_error("repeated run changed logits");
            std::fflush(stdout);
        }
        std::printf("tokens");
        for (auto id : ids) std::printf(" %d", id);
        std::puts("");
        if (argc == 8) {
            std::ofstream out(argv[7], std::ios::binary);
            if (!out.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(int64_t)))
                throw std::runtime_error("could not write logits");
        }
#ifdef INFERENCE_CUDA
        if (!cpu) gpu_close();
#endif
        model_close();
    } catch (const std::exception &error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
