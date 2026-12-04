#include "cpu_folded.hpp"
#include <cstdio>
#include <random>

using namespace crt;
int main() {
    uint64_t reductions = 0, encodings = 0, joins = 0;
    std::mt19937_64 random(20261203);
    std::vector<int64_t> inputs = {0, 1, -1, 127, 128, -128, -129, 255, -256, INT64_MIN,
                                    INT64_MAX, INT64_MAX - 1, INT64_MIN + 1};
    for (int i = 0; i < 200000; ++i) inputs.push_back(int64_t(random()));
    for (int i = 0; i < 20000; ++i) inputs.push_back(int64_t(random()) >> (random() % 64));
    std::vector<int8_t> plane(inputs.size());
    for (uint32_t m = 2; m <= 256; ++m) {
        Plan p{0, 0, m, {{words(1), m, 1, uint32_t((u128(1) << 64) % m)}}};
        auto f = folded::make_fold(p).front();
        for (uint32_t t = 0; t < (1u << 24); ++t)
            reductions += folded::reduce24(t, m, f.magic) != t % m;
        for (unsigned shift : {0u, 14u, 63u}) {
            folded::encode_plane(inputs.data(), inputs.size(), shift, f, plane.data(), false);
            for (size_t j = 0; j < plane.size(); ++j)
                encodings += plane[j] != encode(inputs[j], shift, m);
        }
    }
    Plan p = plan_for_window(0, u128(1) << 122);
    auto fold = folded::make_fold(p);
    for (int trial = 0; trial < 400000; ++trial) {
        Words expected{};
        u128 sum = 0;
        for (size_t c = 0; c < fold.size(); ++c) {
            int32_t d = trial == 0 ? INT32_MIN : trial == 1 ? INT32_MAX : int32_t(random());
            expected = join(expected, d, p.channels[c]);
            sum = folded::join_fold(sum, d, fold[c]);
            joins += !(words(sum) == expected);
        }
    }
    std::printf("mismatches in 4278190080 reductions, %zu encodings, %zu lifts: %llu %llu %llu\n",
                size_t(255)*3*inputs.size(), size_t(400000)*fold.size(), (unsigned long long)reductions,
                (unsigned long long)encodings, (unsigned long long)joins);
    return reductions || encodings || joins;
}
