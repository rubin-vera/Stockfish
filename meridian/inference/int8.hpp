// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone INT8 evaluator. All inputs here follow ReLU.
// Compile with -DMERIDIAN_VNNI=256 or 512 on supported CPUs. Default is AVX2.
#ifndef MERIDIAN_VNNI
#define MERIDIAN_VNNI 0
#endif
#if MERIDIAN_VNNI == 512
#if !defined(__AVX512VNNI__)
#error "512-bit mode requires AVX512VNNI"
#endif
#elif MERIDIAN_VNNI == 256
#if !defined(__AVX512VNNI__) || !defined(__AVX512VL__)
#error "256-bit mode requires AVX512VNNI and AVX512VL"
#endif
#elif MERIDIAN_VNNI != 0
#error "Invalid MERIDIAN_VNNI width"
#endif
namespace q8 {
using I = __m256i;
enum Mode { FP, Weight, Dense, PolicyConv, Tower };
static Mode mode = FP;
static const char *names[] = {"fp32", "w8a32", "dense8", "policy8", "tower8"};
alignas(64) static signed char rows[2048][128], packed[512][128][4];
alignas(64) static float scale[128];
inline signed char quant(float x, float step) {
    return static_cast<signed char>(clamp(lround(x / step), -127L, 127L));
}
// With both operands limited to 127, even the largest pairwise sum fits
// in signed 16 bits, so vpmaddubsw never saturates. Accumulate into int32.
inline I dot4(I acc, I a, I w) {
#if MERIDIAN_VNNI == 256
    return _mm256_dpbusd_epi32(acc, a, w);
#else
    return _mm256_add_epi32(acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(a, w), _mm256_set1_epi16(1)));
#endif
}
template <int N> float encode(const float *src, unsigned char *dst) {
    V peak = _mm256_set1_ps(1e-12f);
    for (int i = 0; i < N; i += 8)
        peak = _mm256_max_ps(peak, _mm256_loadu_ps(src + i));
    float lanes[8];
    _mm256_storeu_ps(lanes, peak);
    float step = *max_element(lanes, lanes + 8) / 127.f;
    V mul = _mm256_set1_ps(1.f / step);
    const I perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < N; i += 32) {
        auto read = [&](int j) {
            return _mm256_cvtps_epi32(_mm256_mul_ps(mul, _mm256_loadu_ps(src + i + j)));
        };
        I a = _mm256_packs_epi32(read(0), read(8)), b = _mm256_packs_epi32(read(16), read(24));
        _mm256_storeu_si256((I *)(dst + i),
                            _mm256_permutevar8x32_epi32(_mm256_packus_epi16(a, b), perm));
    }
    return step;
}
inline int word(const unsigned char *p) {
    int a;
    __builtin_memcpy(&a, p, 4);
    return a;
}
struct Kernel {
    alignas(64) signed char w[9][4][16][4];
    float step[16];
    void init(const Conv<16, 16> &c) {
        for (int o = 0; o < 16; o++) {
            float m = 1e-12f;
            for (auto &k : c.w)
                for (auto &row : k)
                    m = max(m, abs(row[o]));
            step[o] = m / 127;
            for (int k = 0; k < 9; k++)
                for (int j = 0; j < 16; j++)
                    w[k][j / 4][o][j % 4] = quant(c.w[k][j][o], step[o]);
        }
    }
    template <bool act> void apply(const Map &x, const float *bias, float *dst) const {
        alignas(64) unsigned char input[1024], pad[1600]{};
        auto a = encode<1024>(x.data(), input);
        for (int r = 0; r < 8; r++)
            copy_n(input + 128 * r, 128, pad + 16 * (11 + 10 * r));
#if MERIDIAN_VNNI == 512
        // One vector covers all 16 output channels. Reuse each weight
        // vector across a full rank, with eight independent dot products.
        const __m512 mul = _mm512_mul_ps(_mm512_set1_ps(a), _mm512_loadu_ps(step));
        const __m512 offset = _mm512_loadu_ps(bias);
        for (int r = 0; r < 8; r++) {
            __m512i sums[8]{};
            for (int k = 0; k < 9; k++) {
                const auto p = pad + 16 * ((r + k / 3) * 10 + k % 3);
                for (int j = 0; j < 4; j++) {
                    const auto weights = _mm512_load_si512(w[k][j]);
                    for (int t = 0; t < 8; t++) {
                        const auto q = _mm512_set1_epi32(word(p + 16 * t + 4 * j));
                        sums[t] = _mm512_dpbusd_epi32(sums[t], q, weights);
                    }
                }
            }
            for (int t = 0; t < 8; t++) {
                auto y = _mm512_fmadd_ps(mul, _mm512_cvtepi32_ps(sums[t]), offset);
                if constexpr (act)
                    y = _mm512_max_ps(y, _mm512_setzero_ps());
                _mm512_storeu_ps(dst + 16 * (8 * r + t), y);
            }
        }
#else
        for (int s = 0; s < 64; s += 4) {
            I accum[4][2]{};
            for (int k = 0; k < 9; k++) {
                auto p = pad + 16 * ((s / 8 + k / 3) * 10 + s % 8 + k % 3);
                for (int j = 0; j < 4; j++) {
                    I lo = _mm256_load_si256((const I *)w[k][j]);
                    I hi = _mm256_load_si256((const I *)&w[k][j][8]);
                    for (int t = 0; t < 4; t++) {
                        I q = _mm256_set1_epi32(word(p + 16 * t + 4 * j));
                        accum[t][0] = dot4(accum[t][0], q, lo);
                        accum[t][1] = dot4(accum[t][1], q, hi);
                    }
                }
            }
            for (int h = 0; h < 2; h++) {
                V mul = _mm256_mul_ps(_mm256_set1_ps(a), _mm256_loadu_ps(step + 8 * h));
                for (int t = 0; t < 4; t++) {
                    V result = _mm256_fmadd_ps(mul, _mm256_cvtepi32_ps(accum[t][h]),
                                               _mm256_loadu_ps(bias + 8 * h));
                    if constexpr (act)
                        result = _mm256_max_ps(result, _mm256_setzero_ps());
                    _mm256_storeu_ps(dst + 16 * (s + t) + 8 * h, result);
                }
            }
        }
#endif
    }
};
static Kernel kernels[5];
void prepare() {
    for (int o = 0; o < 128; o++) {
        float m = 1e-12f;
        for (auto &row : net.w)
            m = max(m, abs(row[o]));
        scale[o] = m / 127;
        for (int i = 0; i < 2048; i++)
            packed[i / 4][o][i % 4] = rows[i][o] = quant(net.w[i][o], scale[o]);
    }
    for (int b = 0; b < 2; b++) {
        kernels[b * 2].init(net.tower[b].a);
        kernels[b * 2 + 1].init(net.tower[b].b);
    }
    kernels[4].init(net.p1);
}
// Use the same zero-skipping pattern as FP32 but expand weights on demand.
template <int B> void weight(float (&v)[B][2064], float (&fc)[B][128]) {
    for (auto &r : fc)
        fill_n(r, 128, 0.f);
    for (int i = 0; i < 2048; i += 8)
        for (int t = 0; t < B; t++) {
            unsigned bits = _mm256_movemask_ps(
                _mm256_cmp_ps(_mm256_load_ps(v[t] + i), _mm256_setzero_ps(), _CMP_GT_OQ));
            while (bits) {
                int r = i + __builtin_ctz(bits);
                bits &= bits - 1;
                V a = _mm256_set1_ps(v[t][r]);
                for (int j = 0; j < 128; j += 8) {
                    auto bytes = _mm_loadl_epi64((const __m128i *)(rows[r] + j));
                    V w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                    _mm256_store_ps(fc[t] + j, _mm256_fmadd_ps(a, w, _mm256_load_ps(fc[t] + j)));
                }
            }
        }
    for (auto &r : fc)
        for (int j = 0; j < 128; j++)
            r[j] = r[j] * scale[j] + net.b[j];
}
template <int B> void dense(float (&v)[B][2064], float (&fc)[B][128]) {
    alignas(64) unsigned char x[B][2112];
#if MERIDIAN_VNNI == 512
    alignas(64) __m512i acc[B][8]{};
#else
    alignas(64) I acc[B][16]{};
#endif
    float step[B];
    for (int t = 0; t < B; t++)
        step[t] = encode<2048>(v[t], x[t]);
    for (int i = 0; i < 512; i++)
        for (int t = 0; t < B; t++) {
            int bits = word(x[t] + 4 * i);
            if (!bits)
                continue;
#if MERIDIAN_VNNI == 512
            const auto q = _mm512_set1_epi32(bits);
            for (int j = 0; j < 8; j++)
                acc[t][j] = _mm512_dpbusd_epi32(acc[t][j], q,
                                                _mm512_load_si512(&packed[i][j * 16]));
#else
            I q = _mm256_set1_epi32(bits);
            for (int j = 0; j < 16; j++)
                acc[t][j] = dot4(acc[t][j], q, _mm256_load_si256((const I *)&packed[i][j * 8]));
#endif
        }
    for (int t = 0; t < B; t++)
#if MERIDIAN_VNNI == 512
        for (int j = 0; j < 128; j += 16) {
            auto mul = _mm512_mul_ps(_mm512_set1_ps(step[t]), _mm512_load_ps(scale + j));
            auto y = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t][j / 16]), mul,
                                     _mm512_loadu_ps(net.b + j));
            _mm512_storeu_ps(fc[t] + j, y);
        }
#else
        for (int j = 0; j < 128; j += 8) {
            V mul = _mm256_mul_ps(_mm256_set1_ps(step[t]), _mm256_load_ps(scale + j));
            _mm256_store_ps(fc[t] + j, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t][j / 8]), mul,
                                                       _mm256_loadu_ps(net.b + j)));
        }
#endif
}

// Verify exact dot products, packing order, edge handling and dequantization
// against scalar arithmetic before timing. The independent NumPy reference
// then measures approximation error against the original floating point model.
void self_test() {
    alignas(64) float sample[1][2064]{}, fc[1][128];
    auto near = [](float a, float b) {
        if (!isfinite(a) || !isfinite(b) || abs(a - b) > 1e-5f * (1 + abs(b)))
            throw runtime_error("INT8 scalar check failed");
    };
    for (int i = 0; i < 2048; i++)
        sample[0][i] = float((i * 37 + 13) % 128);
    dense(sample, fc);
    for (int o = 0; o < 128; o++) {
        int sum = 0;
        for (int i = 0; i < 2048; i++)
            sum += int(sample[0][i]) * rows[i][o];
        near(fc[0][o], sum * scale[o] + net.b[o]);
    }
    Map x, y;
    copy_n(sample[0], 1024, x.begin());
    for (int l = 0; l < 5; l++) {
        const auto &filter = l == 4 ? net.p1 : l % 2 ? net.tower[l / 2].b : net.tower[l / 2].a;
        kernels[l].apply<false>(x, filter.b, y.data());
        for (int s = 0; s < 64; s++)
            for (int o = 0; o < 16; o++) {
                int sum = 0;
                for (int k = 0; k < 9; k++) {
                    int r = s / 8 + k / 3 - 1, f = s % 8 + k % 3 - 1;
                    if (unsigned(r) >= 8 || unsigned(f) >= 8)
                        continue;
                    for (int i = 0; i < 16; i++)
                        sum += int(x[16 * (r * 8 + f) + i]) *
                               quant(filter.w[k][i][o], kernels[l].step[o]);
                }
                near(y[s * 16 + o], sum * kernels[l].step[o] + filter.b[o]);
            }
    }
}
} // namespace q8
