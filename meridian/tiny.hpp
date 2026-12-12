// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "backend.hpp"
#include "inference/kernel.hpp"
namespace tiny {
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

class TinyGyal final : public Backend {
  public:
    void load(const string &path) {
        ifstream f(path, ios::binary);
        auto model = make_unique<Model>();
        char magic[4];
        if (!f.read(magic, 4) || string(magic, 4) != "MRD2" ||
            !f.read((char *)model.get(), sizeof(Model)) || f.peek() != EOF)
            throw runtime_error("invalid or missing Tiny Gyal model: " + path);
        net = *model;
        for (int o = 0; o < 80; o++)
            for (int k = 0; k < 9; k++)
                for (int i = 0; i < 16; i++)
                    finalWeights[o][k][i] = net.p2.w[k][i][o];
        fast::prepare();
    }
    float infer(const Position &p, span<const Frame> history, span<const Move> legal,
                float *logits) override {
        Input in{};
        auto current = &history.back();
        int count = history.size();
        Color us = p.side_to_move();
        for (int h = 0; h < min(8, count); h++) {
            const auto &frame = current[-h];
            for (int s = 0; s < 64; s++) {
                auto pc = frame.board[s];
                auto dst = in.f[relative_square(us, Square(s))] + 13 * h;
                if (pc)
                    dst[(color_of(pc) == us ? 0 : 6) + type_of(pc) - 1] = 1;
                dst[12] = frame.repeated;
            }
        }
        for (int s = 0; s < 64; s++) {
            auto aux = in.f[s] + 104;
            aux[0] = p.can_castle(us & QUEEN_SIDE);
            aux[1] = p.can_castle(us & KING_SIDE);
            aux[2] = p.can_castle((~us) & QUEEN_SIDE);
            aux[3] = p.can_castle((~us) & KING_SIDE);
            aux[4] = us == BLACK;
            aux[5] = float(p.rule50_count());
            aux[7] = 1;
        }

        fast::inputs[0].encode(in);
        if (legal.empty()) {
            Worker<1, 0> worker;
            worker.run(0);
            return worker.out[0].value;
        }
        auto &list = tiny::moves[0];
        list.n = 0;
        for (auto m : legal)
            list.idx[list.n++] = 80 * relative_square(us, m.from_sq()) + plane(m, us);
        Worker<1, 2> worker;
        worker.run(0);
        copy_n(worker.out[0].logits, list.n, logits);
        return worker.out[0].value;
    }
};
} // namespace tiny
