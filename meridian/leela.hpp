// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "features.hpp"
#include <fstream>
#include <numeric>

namespace leela {
using F = vector<float>;
struct Frame {
    array<Piece, 64> board{};
    bool repeated = false;
    Key key = 0;
    void set(const Position &p) {
        board = p.piece_array();
        repeated = p.state()->repetition != 0;
        key = p.state()->key ^ (repeated ? 0x8116fd321788f0caULL : 0);
    }
};

// Classical Lc0 coordinates. The regular pawn move doubles as knight promotion.
// Castling is encoded king-to-rook, which matches Stockfish's internal Move.
inline int plane(Move m, Color side) {
    Square a = relative_square(side, m.from_sq()), b = relative_square(side, m.to_sq());
    int dx = file_of(b) - file_of(a), dy = rank_of(b) - rank_of(a);
    if (m.type_of() == PROMOTION && m.promotion_type() != KNIGHT)
        return 64 + 3 * (dx + 1) +
               (m.promotion_type() == ROOK     ? 0
                : m.promotion_type() == BISHOP ? 1
                                               : 2);
    if (abs(dx) * abs(dy) == 2) {
        constexpr int k[] = {17, 10, -6, -15, -17, -10, 6, 15};
        return 56 + int(find(begin(k), end(k), dx + 8 * dy) - begin(k));
    }
    int dir = dx > 0   ? (dy > 0    ? 1
                          : dy == 0 ? 2
                                    : 3)
              : dx < 0 ? (dy < 0    ? 5
                          : dy == 0 ? 6
                                    : 7)
              : dy > 0 ? 0
                       : 4;
    return dir * 7 + max(abs(dx), abs(dy)) - 1;
}
inline F readFloats(istream &f, int n) {
    F a(n);
    f.read(reinterpret_cast<char *>(a.data()), 4 * n);
    if (!f || !all_of(a.begin(), a.end(), [](float x) { return isfinite(x); }))
        throw runtime_error("invalid weights");
    return a;
}
inline int integer(istream &f, int lo, int hi) {
    int v = 0;
    f.read(reinterpret_cast<char *>(&v), 4);
    if (!f || v < lo || v > hi)
        throw runtime_error("invalid model shape");
    return v;
}
struct Conv {
    int in, out;
    F w, b;
    void load(istream &f, int i, int o, bool final = false) {
        in = i;
        out = o;
        auto raw = readFloats(f, 9 * i * o);
        b = readFloats(f, o);
        w.resize(raw.size());
        for (int y = 0; y < o; y++)
            for (int x = 0; x < i; x++)
                for (int k = 0; k < 9; k++)
                    w[final ? (y * 9 + k) * i + x : (k * i + x) * o + y] = raw[(y * i + x) * 9 + k];
    }
    // Scatter only nonzero inputs. Channels are contiguous at each square.
    void run(const F &src, F &dst, bool relu = true) const {
        dst.resize(64 * out);
        for (int s = 0; s < 64; s++)
            copy(b.begin(), b.end(), dst.begin() + s * out);
        for (int s = 0; s < 64; s++)
            for (int c = 0; c < in; c++) {
                float v = src[s * in + c];
                if (v == 0)
                    continue;
                for (int y = -1; y <= 1; y++)
                    for (int x = -1; x <= 1; x++) {
                        if (unsigned(s / 8 - y) >= 8 || unsigned(s % 8 - x) >= 8)
                            continue;
                        float *__restrict d = dst.data() + (s - 8 * y - x) * out;
                        const float *__restrict a = w.data() + ((4 + 3 * y + x) * in + c) * out;
                        if (out == 16) {
                            for (int j = 0; j < 16; j++)
                                d[j] += a[j] * v;
                        } else
                            for (int j = 0; j < out; j++)
                                d[j] += a[j] * v;
                    }
            }
        if (relu)
            for (auto &v : dst)
                v = max(0.f, v);
    }
    float logit(const F &src, int s, int o) const {
        float z = b[o];
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                if (unsigned(s / 8 + y) >= 8 || unsigned(s % 8 + x) >= 8)
                    continue;
                const float *a = w.data() + (o * 9 + 4 + 3 * y + x) * in;
                const float *v = src.data() + (s + 8 * y + x) * in;
                for (int j = 0; j < in; j++)
                    z += a[j] * v[j];
            }
        return z;
    }
};
struct Block {
    Conv one, two;
    F w1, b1, w2, b2;
    void load(istream &f, int n) {
        one.load(f, n, n);
        two.load(f, n, n);
        int h = integer(f, 0, 512);
        if (h) {
            w1 = readFloats(f, h * n);
            b1 = readFloats(f, h);
            w2 = readFloats(f, 2 * n * h);
            b2 = readFloats(f, 2 * n);
        }
    }
    void run(F &x, F &tmp, F &y) const {
        one.run(x, tmp);
        two.run(tmp, y, false);
        int n = one.in, h = int(b1.size());
        float avg[256]{}, hidden[512], g[512];
        if (h) {
            for (int s = 0; s < 64; s++)
                for (int j = 0; j < n; j++)
                    avg[j] += y[s * n + j] / 64;
            for (int j = 0; j < h; j++)
                hidden[j] = max(0.f, inner_product(avg, avg + n, w1.begin() + j * n, b1[j]));
            for (int j = 0; j < 2 * n; j++)
                g[j] = inner_product(hidden, hidden + h, w2.begin() + j * h, b2[j]);
            for (int j = 0; j < n; j++)
                g[j] = 1.f / (1.f + exp(-g[j]));
        }
        for (int s = 0; s < 64; s++)
            for (int j = 0; j < n; j++) {
                int k = s * n + j;
                x[k] = max(0.f, x[k] + (h ? g[j] * y[k] + g[n + j] : y[k]));
            }
    }
};
struct Net {
    Conv input, policy, output;
    vector<Block> blocks;
    F planes, x, tmp, y;
    void load(const string &path) {
        ifstream f(path, ios::binary);
        char magic[4];
        if (!f.read(magic, 4) || string(magic, 4) != "MRD1")
            throw runtime_error("cannot load " + path);
        int n = integer(f, 1, 256);
        blocks.resize(integer(f, 1, 64));
        input.load(f, 112, n);
        for (auto &block : blocks)
            block.load(f, n);
        policy.load(f, n, n);
        output.load(f, n, integer(f, 73, 128), true);
        if (f.peek() != EOF)
            throw runtime_error("unexpected trailing data");
    }
    void forward(const Position &p, const Frame *current, int count) {
        Color us = p.side_to_move();
        planes.assign(64 * 112, 0.f);
        for (int h = 0; h < min(8, count); h++) {
            const auto &frame = current[-h];
            for (int s = 0; s < 64; s++) {
                auto pc = frame.board[s];
                auto dst = &planes[112 * relative_square(us, Square(s)) + 13 * h];
                if (pc)
                    dst[(color_of(pc) == us ? 0 : 6) + type_of(pc) - 1] = 1;
                dst[12] = frame.repeated;
            }
        }
        for (int s = 0; s < 64; s++) {
            auto aux = planes.data() + 112 * s + 104;
            aux[0] = p.can_castle(us & QUEEN_SIDE);
            aux[1] = p.can_castle(us & KING_SIDE);
            aux[2] = p.can_castle((~us) & QUEEN_SIDE);
            aux[3] = p.can_castle((~us) & KING_SIDE);
            aux[4] = us == BLACK;
            aux[5] = float(p.rule50_count());
            aux[7] = 1;
        }
        input.run(planes, x);
        for (auto &block : blocks)
            block.run(x, tmp, y);
        policy.run(x, tmp);
    }
    float score(Move m, Color us) const {
        return output.logit(tmp, relative_square(us, m.from_sq()), plane(m, us));
    }
};
} // namespace leela
