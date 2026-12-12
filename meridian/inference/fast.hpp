// SPDX-License-Identifier: GPL-3.0-or-later
// Include after the fixed Tiny Gyal model declarations.
namespace fast {
// Compact encoding of binary history planes, with spatially uniform features
// stored once. No weights or network results are used when encoding a board.
struct Sparse {
    struct Entry {
        unsigned short square, plane;
    };
    Entry active[64 * 96];
    int count = 0;
    float uniform[16]{};
    void encode(const Input &x) {
        count = 0;
        for (int s = 0; s < 64; s++)
            for (int c = 0; c < 112; c++) {
                float a = x.f[s][c];
                if (c >= 104 || c % 13 == 12) {
                    int j = c >= 104 ? 8 + c - 104 : c / 13;
                    if (!s)
                        uniform[j] = a;
                    if (uniform[j] != a)
                        throw runtime_error("expected constant plane");
                } else if (a != 0) {
                    if (a != 1)
                        throw runtime_error("expected binary plane");
                    active[count++] = {static_cast<unsigned short>((s / 8 + 1) * 10 + s % 8 + 1),
                                       static_cast<unsigned short>(c)};
                }
            }
    }
};
static Sparse inputs[64];
alignas(64) static float scatter[112][9][16], constant[16][9][16];
static int edge[64];
inline void prepare_input() {
    for (int s = 0; s < 64; s++) {
        int a = s / 8, b = s % 8;
        edge[s] = 3 * ((a > 0) + (a == 7)) + (b > 0) + (b == 7);
    }
    for (int c = 0; c < 112; c++)
        for (int k = 0; k < 9; k++)
            copy_n(net.first.w[8 - k][c], 16, scatter[c][k]);
    for (int j = 0; j < 16; j++)
        for (int e = 0; e < 9; e++)
            for (int k = 0; k < 9; k++) {
                int y = e / 3 + k / 3 - 1, x = e % 3 + k % 3 - 1;
                if (unsigned(y) >= 3 || unsigned(x) >= 3)
                    continue;
                int c = j < 8 ? j * 13 + 12 : 104 + j - 8;
                for (int i = 0; i < 16; i++)
                    constant[j][e][i] += net.first.w[k][c][i];
            }
}
inline void initial(const Sparse &x, Map &y) {
    alignas(64) float base[9][16];
    for (auto &a : base)
        copy_n(net.first.b, 16, a);
    for (int j = 0; j < 16; j++)
        if (x.uniform[j] != 0)
            for (int e = 0; e < 9; e++)
                for (int i = 0; i < 16; i++)
                    base[e][i] += constant[j][e][i] * x.uniform[j];
    alignas(64) float a[100][16]{};
    for (int n = 0; n < x.count; n++) {
        auto [s, c] = x.active[n];
#pragma GCC unroll 9
        for (int k = 0; k < 9; k++) {
            auto d = a[s - 11 + k / 3 * 10 + k % 3];
            for (int i = 0; i < 16; i++)
                d[i] += scatter[c][k][i];
        }
    }
    for (int s = 0; s < 64; s++)
        for (int i = 0; i < 16; i++)
            y[s * 16 + i] = relu(a[11 + s / 8 * 10 + s % 8][i] + base[edge[s]][i]);
}

// F(2x2,3x3) Winograd. Each 4x4 patch generates four output squares.
// Transform a filter once at load time, not once per board.
template <int O> struct Filter {
    alignas(64) float w[16][O / 16][16][16];
    void prepare(const Conv<16, O> &c) {
        constexpr float G[4][3] = {{1, 0, 0}, {.5f, .5f, .5f}, {.5f, -.5f, .5f}, {0, 0, 1}};
        for (int r = 0; r < 4; r++)
            for (int f = 0; f < 4; f++)
                for (int o = 0; o < O; o++)
                    for (int i = 0; i < 16; i++) {
                        float v = 0;
                        for (int u = 0; u < 3; u++)
                            for (int j = 0; j < 3; j++)
                                v += G[r][u] * G[f][j] * c.w[3 * u + j][i][o];
                        w[4 * r + f][o / 16][i][o % 16] = v;
                    }
    }
};
static Filter<16> filters[5];
static Filter<80> last;
inline void prepare() {
    prepare_input();
    for (int b = 0; b < 2; b++) {
        filters[b * 2].prepare(net.tower[b].a);
        filters[b * 2 + 1].prepare(net.tower[b].b);
    }
    filters[4].prepare(net.p1);
    last.prepare(net.p2);
}
inline void bt(V a, V b, V c, V d, V &x, V &y, V &z, V &t) {
    x = a - c;
    y = b + c;
    z = c - b;
    t = b - d;
}
template <int O, bool Act>
void winograd(const Map &x, const Filter<O> &kernel, const float *bias, float *dest) {
    alignas(64) float pad[100][16]{};
    for (int s = 0; s < 64; s++)
        copy_n(x.data() + 16 * s, 16, pad[11 + s / 8 * 10 + s % 8]);
    alignas(64) float u[16][16][16], z[16][16][16];
    for (int t = 0; t < 16; t++)
        for (int c = 0; c < 16; c += 8) {
            V m[4][4];
            for (int r = 0; r < 4; r++) {
                int s = (t / 4 * 2 + r) * 10 + (t % 4) * 2;
                bt(_mm256_load_ps(pad[s] + c), _mm256_load_ps(pad[s + 1] + c),
                   _mm256_load_ps(pad[s + 2] + c), _mm256_load_ps(pad[s + 3] + c), m[r][0], m[r][1],
                   m[r][2], m[r][3]);
            }
            for (int j = 0; j < 4; j++) {
                V a, b, d, e;
                bt(m[0][j], m[1][j], m[2][j], m[3][j], a, b, d, e);
                _mm256_store_ps(u[j][t] + c, a);
                _mm256_store_ps(u[4 + j][t] + c, b);
                _mm256_store_ps(u[8 + j][t] + c, d);
                _mm256_store_ps(u[12 + j][t] + c, e);
            }
        }
    for (int g = 0; g < O / 16; g++) {
        for (int j = 0; j < 16; j++)
            for (int t = 0; t < 16; t += 4) {
                V a[4]{}, b[4]{};
                for (int i = 0; i < 16; i++) {
                    V lo = _mm256_load_ps(kernel.w[j][g][i]),
                      hi = _mm256_load_ps(kernel.w[j][g][i] + 8);
                    for (int p = 0; p < 4; p++) {
                        V v = _mm256_set1_ps(u[j][t + p][i]);
                        a[p] = _mm256_fmadd_ps(v, lo, a[p]);
                        b[p] = _mm256_fmadd_ps(v, hi, b[p]);
                    }
                }
                for (int p = 0; p < 4; p++) {
                    _mm256_store_ps(z[j][t + p], a[p]);
                    _mm256_store_ps(z[j][t + p] + 8, b[p]);
                }
            }
        for (int t = 0; t < 16; t++)
            for (int c = 0; c < 16; c += 8) {
                V m[4][2];
                for (int r = 0; r < 4; r++) {
                    V a = _mm256_load_ps(z[4 * r][t] + c), b = _mm256_load_ps(z[4 * r + 1][t] + c);
                    V d = _mm256_load_ps(z[4 * r + 2][t] + c),
                      e = _mm256_load_ps(z[4 * r + 3][t] + c);
                    m[r][0] = a + b + d;
                    m[r][1] = b - d - e;
                }
                for (int f = 0; f < 2; f++) {
                    V offset = _mm256_loadu_ps(bias + 16 * g + c);
                    V a = offset + (m[0][f] + m[1][f] + m[2][f]);
                    V b = offset + (m[1][f] - m[2][f] - m[3][f]);
                    if constexpr (Act) {
                        a = _mm256_max_ps(a, _mm256_setzero_ps());
                        b = _mm256_max_ps(b, _mm256_setzero_ps());
                    }
                    float *p = dest + (t / 4 * 16 + t % 4 * 2 + f) * O + 16 * g + c;
                    _mm256_storeu_ps(p, a);
                    _mm256_storeu_ps(p + 8 * O, b);
                }
            }
    }
}
} // namespace fast
