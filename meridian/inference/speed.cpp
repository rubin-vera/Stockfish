// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
using V = __m256;
template <int I, int O, int K = 9> struct Conv {
    float w[K][I][O], b[O];
};
struct Block {
    Conv<16, 16> a, b;
    float w1[16][16], b1[16], w2[32][16], b2[32];
};
struct Model {
    Conv<112, 16> first;
    Block tower[2];
    Conv<16, 16> p1;
    Conv<16, 80> p2;
    Conv<16, 32, 1> v;
    float w[2048][128], b[128], last[128], bias;
};
struct Input {
    float f[64][112];
};
struct Answer {
    float value, logits[64 * 80];
};
struct Legal {
    int n, idx[128];
};
static Legal moves[64];
alignas(64) static Model net;
static float finalWeights[80][9][16];
static Input boards[64];
static Answer refout[64];
static_assert(sizeof(Model) == 303921 * 4);
using Map = array<float, 64 * 16>;
inline float relu(float x) { return max(0.f, x); }
#include "fast.hpp"
inline void first(const Input &x, Map &y) {
    for (int s = 0; s < 64; s++)
        copy_n(net.first.b, 16, y.data() + s * 16);
    for (int s = 0; s < 64; s++)
        for (int c = 0; c < 112; c++) {
            float v = x.f[s][c];
            if (v == 0)
                continue;
            for (int r = max(-1, s / 8 - 7); r <= min(1, s / 8); r++)
                for (int f = max(-1, s % 8 - 7); f <= min(1, s % 8); f++) {
                    float *__restrict a = y.data() + 16 * (s - 8 * r - f);
                    auto w = net.first.w[4 + r * 3 + f][c];
                    for (int j = 0; j < 16; j++)
                        a[j] += v * w[j];
                }
        }
    for (float &v : y)
        v = relu(v);
}
// Four squares x 16 output channels in registers. The same kernel
// also computes the 1x1 convolution of the value head.
template <int O, int K, bool Act> void conv(const Map &x, const Conv<16, O, K> &layer, float *out) {
    alignas(32) float padded[100 * 16]{};
    if constexpr (K == 9)
        for (int r = 0; r < 8; r++)
            copy_n(x.data() + 128 * r, 128, padded + 16 * (11 + r * 10));
    for (int s = 0; s < 64; s += 4)
        for (int o = 0; o < O; o += 16) {
            V a[4], b[4];
            for (int t = 0; t < 4; t++) {
                a[t] = _mm256_loadu_ps(layer.b + o);
                b[t] = _mm256_loadu_ps(layer.b + o + 8);
            }
            for (int k = 0; k < K; k++) {
                const float *p = K == 1 ? x.data() + 16 * s
                                        : padded + 16 * ((s / 8 + k / 3) * 10 + s % 8 + k % 3);
                for (int i = 0; i < 16; i++) {
                    V lo = _mm256_loadu_ps(layer.w[k][i] + o),
                      hi = _mm256_loadu_ps(layer.w[k][i] + o + 8);
                    for (int t = 0; t < 4; t++) {
                        V v = _mm256_set1_ps(p[16 * t + i]);
                        a[t] = _mm256_fmadd_ps(v, lo, a[t]);
                        b[t] = _mm256_fmadd_ps(v, hi, b[t]);
                    }
                }
            }
            for (int t = 0; t < 4; t++) {
                if constexpr (Act) {
                    a[t] = _mm256_max_ps(a[t], _mm256_setzero_ps());
                    b[t] = _mm256_max_ps(b[t], _mm256_setzero_ps());
                }
                _mm256_storeu_ps(out + (s + t) * O + o, a[t]);
                _mm256_storeu_ps(out + (s + t) * O + o + 8, b[t]);
            }
        }
}
#include "int8.hpp"
void trunk(int idx, Map &x) {
    Map y, z;
#ifdef DENSE_INPUT
    first(boards[idx], x);
#else
    fast::initial(fast::inputs[idx], x);
#endif
    int n = 0;
    for (auto &block : net.tower) {
        if (q8::mode == q8::Tower) {
            q8::kernels[n++].apply<true>(x, block.a.b, y.data());
            q8::kernels[n++].apply<false>(y, block.b.b, z.data());
        } else {
#ifdef DIRECT
            conv<16, 9, true>(x, block.a, y.data());
            conv<16, 9, false>(y, block.b, z.data());
#else
            fast::winograd<16, true>(x, fast::filters[n++], block.a.b, y.data());
            fast::winograd<16, false>(y, fast::filters[n++], block.b.b, z.data());
#endif
        }
        float avg[16]{}, h[16], g[32];
        for (int s = 0; s < 64; s++)
            for (int i = 0; i < 16; i++)
                avg[i] += z[16 * s + i] / 64;
        for (int i = 0; i < 16; i++)
            h[i] = relu(inner_product(avg, avg + 16, block.w1[i], block.b1[i]));
        for (int i = 0; i < 32; i++)
            g[i] = inner_product(h, h + 16, block.w2[i], block.b2[i]);
        for (int i = 0; i < 16; i++)
            g[i] = 1.f / (1.f + exp(-g[i]));
        for (int s = 0; s < 64; s++)
            for (int i = 0; i < 16; i++) {
                int k = 16 * s + i;
                x[k] = relu(x[k] + z[k] * g[i] + g[16 + i]);
            }
    }
}
template <int B, int Policy> struct Worker {
    alignas(64) float v[B][2048 + 16], fc[B][128];
    Answer out[B];
    // Batch the large value projection across boards for weight reuse.
    __attribute__((noinline)) void run(int offset) {
        for (int t = 0; t < B; t++) {
            Map x, tmp;
            trunk((offset + t) % 64, x);
            if constexpr (Policy) {
                if (q8::mode == q8::Tower || q8::mode == q8::PolicyConv)
                    q8::kernels[4].apply<true>(x, net.p1.b, tmp.data());
                else
#ifdef DIRECT
                    conv<16, 9, true>(x, net.p1, tmp.data());
#else
                    fast::winograd<16, true>(x, fast::filters[4], net.p1.b, tmp.data());
#endif
                if constexpr (Policy == 1)
#ifdef DIRECT
                    conv<80, 9, false>(tmp, net.p2, out[t].logits);
#else
                    fast::winograd<80, false>(tmp, fast::last, net.p2.b, out[t].logits);
#endif
                else {
                    auto &list = moves[(offset + t) % 64];
                    for (int j = 0; j < list.n; j++) {
                        int index = list.idx[j], s = index / 80, o = index % 80;
                        float score = net.p2.b[o];
                        V acc = _mm256_setzero_ps();
                        for (int k = 0; k < 9; k++) {
                            int row = s / 8 + k / 3 - 1, col = s % 8 + k % 3 - 1;
                            if (unsigned(row) >= 8 || unsigned(col) >= 8)
                                continue;
                            for (int a : {0, 8})
                                acc = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(finalWeights[o][k] + a),
                                    _mm256_loadu_ps(tmp.data() + (8 * row + col) * 16 + a), acc);
                        }
                        float partial[8];
                        _mm256_storeu_ps(partial, acc);
                        for (float v : partial)
                            score += v;
                        out[t].logits[j] = score;
                    }
                }
            }
            conv<32, 1, true>(x, net.v, v[t]);
            copy_n(net.b, 128, fc[t]);
        }
        if (q8::mode == q8::Weight)
            q8::weight(v, fc);
        else if (q8::mode != q8::FP)
            q8::dense(v, fc);
        else {
#ifdef SCALAR_SKIP
            for (int i = 0; i < 2048; i++) {
                auto w = net.w[i];
                for (int t = 0; t < B; t++) {
                    float a = v[t][i];
                    if (a == 0)
                        continue;
                    for (int j = 0; j < 128; j++)
                        fc[t][j] += a * w[j];
                }
            }
#else
            // Skip entire inactive rows of the 2048 x 128 projection without
            // branching on each individual ReLU. Work on eight input rows at a time.
            for (int i = 0; i < 2048; i += 8) {
                for (int t = 0; t < B; t++) {
                    unsigned bits = _mm256_movemask_ps(
                        _mm256_cmp_ps(_mm256_load_ps(v[t] + i), _mm256_setzero_ps(), _CMP_GT_OQ));
                    while (bits) {
                        int r = i + __builtin_ctz(bits);
                        bits &= bits - 1;
                        V a = _mm256_set1_ps(v[t][r]);
#pragma GCC unroll 16
                        for (int j = 0; j < 128; j += 8)
                            _mm256_store_ps(fc[t] + j,
                                            _mm256_fmadd_ps(a, _mm256_loadu_ps(net.w[r] + j),
                                                            _mm256_load_ps(fc[t] + j)));
                    }
                }
            }
#endif
        }
        for (int t = 0; t < B; t++) {
            float z = net.bias;
            for (int i = 0; i < 128; i++)
                z += relu(fc[t][i]) * net.last[i];
            out[t].value = tanh(z);
        }
    }
};
template <int B, int P> void bench(int threads, double seconds, int reps) {
    // Validate each instantiated kernel, including offset wraparound.
    auto test = make_unique<Worker<B, P>>();
    float maxError = 0;
    auto check_error = [&](float x, float ref) {
        if (!isfinite(x) || !isfinite(ref) || (q8::mode == q8::FP && abs(x - ref) > 1e-4f))
            throw runtime_error("failed FP64 reference check");
        maxError = max(maxError, abs(x - ref));
    };
    for (int k = 13; k < 77; k += B) {
        test->run(k);
        for (int t = 0; t < B; t++) {
            int idx = (k + t) % 64;
            auto &a = test->out[t];
            auto &b = refout[idx];
            check_error(a.value, b.value);
            if constexpr (P == 1)
                for (int j = 0; j < 5120; j++)
                    check_error(a.logits[j], b.logits[j]);
            if constexpr (P == 2)
                for (int j = 0; j < moves[idx].n; j++)
                    check_error(a.logits[j], b.logits[moves[idx].idx[j]]);
        }
    }
    vector<double> rates;
    double check = 0;
    for (int r = 0; r < reps; r++) {
        Clock::time_point start;
        barrier gate(threads, [&]() noexcept { start = Clock::now(); });
        vector<thread> pool;
        vector<double> sums(threads), elapsed(threads);
        vector<long long> count(threads);
        for (int n = 0; n < threads; n++)
            pool.emplace_back([&, n] {
                auto storage = make_unique<Worker<B, P>>();
                auto &w = *storage;
                for (int i = 0; i < 64; i += B)
                    w.run(i);
                long long k = 0;
                double sum = 0, dt;
                gate.arrive_and_wait();
                do {
                    for (int i = 0; i < 32; i += B) {
                        w.run((k + 13 * n) % 64);
                        for (int t = 0; t < B; t++) {
                            sum += w.out[t].value;
                            if constexpr (P == 2)
                                sum += w.out[t].logits[0];
                            if constexpr (P == 1)
                                sum += w.out[t].logits[(k + t) % 5120];
                        }
                        k += B;
                    }
                    dt = chrono::duration<double>(Clock::now() - start).count();
                } while (dt < seconds);
                sums[n] = sum;
                count[n] = k;
                elapsed[n] = dt;
            });
        for (auto &t : pool)
            t.join();
        check += accumulate(sums.begin(), sums.end(), 0.);
        rates.push_back(accumulate(count.begin(), count.end(), 0LL) /
                        *max_element(elapsed.begin(), elapsed.end()));
    }
    sort(rates.begin(), rates.end());
    auto median = rates[reps / 2];
    cout << q8::names[q8::mode] << " "
         << (P == 2 ? "legal"
             : P    ? "both"
                    : "value")
         << " threads " << threads << " batch " << B << " positions/s " << round(median) << " min "
         << round(rates.front()) << " max " << round(rates.back()) << " maxerr " << maxError
         << " checksum " << check << endl;
}
int main(int argc, char **argv) {
    if (argc < 2)
        return 1;
    ifstream f(argv[1], ios::binary);
    for (auto span : {pair<void *, size_t>{&net, sizeof net},
                      {boards, sizeof boards},
                      {refout, sizeof refout},
                      {moves, sizeof moves}})
        if (!f.read((char *)span.first, span.second))
            return 2;
    for (int o = 0; o < 80; o++)
        for (int k = 0; k < 9; k++)
            for (int i = 0; i < 16; i++)
                finalWeights[o][k][i] = net.p2.w[k][i][o];
    fast::prepare();
    for (int i = 0; i < 64; i++)
        fast::inputs[i].encode(boards[i]);
    double seconds = argc > 2 ? stod(argv[2]) : 1.;
    int reps = argc > 3 ? max(1, stoi(argv[3])) : 3;
    if (argc < 5 || string(argv[4]) != "--int8") {
        for (int n : {1, 4}) {
            bench<1, true>(n, seconds, reps);

            bench<8, true>(n, seconds, reps);
            bench<32, true>(n, seconds, reps);
            bench<1, 2>(n, seconds, reps);
            bench<4, 2>(n, seconds, reps);
            bench<8, 2>(n, seconds, reps);
            bench<16, 2>(n, seconds, reps);
            bench<32, 2>(n, seconds, reps);
            bench<64, 2>(n, seconds, reps);
            bench<1, false>(n, seconds, reps);
            bench<8, 0>(n, seconds, reps);
            bench<32, 0>(n, seconds, reps);
        }

        return 0;
    }
    q8::prepare();
    q8::self_test();
    for (auto mode : {q8::FP, q8::Weight, q8::Dense, q8::PolicyConv, q8::Tower}) {
        q8::mode = mode;
        Worker<1, 2> test;
        double err = 0, peak = 0, delta = 0;
        int hits = 0, m = 0;
        for (int k = 0; k < 64; k++) {
            test.run(k);
            auto &a = test.out[0];
            auto &b = refout[k];
            double d = abs(a.value - b.value);
            err += d;
            peak = max(peak, d);
            int i1 = 0, i2 = 0;
            for (int i = 0; i < moves[k].n; i++) {
                int j = moves[k].idx[i];
                if (a.logits[i] > a.logits[i1])
                    i1 = i;
                if (b.logits[j] > b.logits[moves[k].idx[i2]])
                    i2 = i;
                delta += abs(a.logits[i] - b.logits[j]);
                m++;
            }
            hits += i1 == i2;
        }
        cout << q8::names[mode] << " value_mae " << err / 64 << " value_max " << peak
             << " legal_logit_mae " << delta / m << " top1 " << hits << "/64" << endl;
    }
    for (int n : {1, 4})
        for (int k = 0; k < 5; k++) {
            q8::mode = q8::Mode(n == 1 ? k : 4 - k);
            bench<1, 2>(n, seconds, reps);
            bench<8, 2>(n, seconds, reps);
            if (q8::mode != q8::PolicyConv)
                bench<1, 0>(n, seconds, reps);
        }
}
