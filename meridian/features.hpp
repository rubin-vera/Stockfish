// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "position.h"
#include "movegen.h"
#include <cmath>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <array>
#include <vector>
using namespace Stockfish;
using namespace std;

inline string uci(Move m) {
    if (!m)
        return "0000";
    auto name = [](Square s) { return string{char('a' + file_of(s)), char('1' + rank_of(s))}; };
    Square to = m.to_sq();
    if (m.type_of() == CASTLING)
        to = Square(m.from_sq() + (to > m.from_sq() ? 2 : -2));
    string s = name(m.from_sq()) + name(to);
    if (m.type_of() == PROMOTION)
        s += "  nbrq"[m.promotion_type()];
    return s;
}

constexpr int NF = 64;
using Features = array<float, NF>;
// Move features shared by offline training and online inference.
inline Features features(const Position &p, Move m) {
    Features x{};
    Color c = p.side_to_move();
    Square a = m.from_sq(), b = m.to_sq();
    PieceType piece = type_of(p.moved_piece(m));
    bool castle = m.type_of() == CASTLING;
    PieceType victim = m.type_of() == EN_PASSANT ? PAWN
                       : castle                  ? NO_PIECE_TYPE
                                                 : type_of(p.piece_on(b));
    x[piece] = 1;
    x[7 + victim] = 1;
    x[14] = castle;
    x[15] = m.type_of() == PROMOTION;
    x[16] = p.gives_check(m);
    x[17] = bool(p.checkers());
    x[18] = p.see_ge(m);
    x[19] = p.see_ge(m, 1);
    x[20] = popcount(p.pieces()) / 32.f;
    x[21] = popcount(p.pieces(PAWN)) / 16.f;
    x[22] = file_of(b) == file_of(a);
    x[23] = (relative_rank(c, b) - relative_rank(c, a)) / 7.f;
    for (int i = 0; i < 2; ++i) {
        Square s = i ? b : a;
        int t = i ? 44 : 24;
        int f = file_of(s), r = relative_rank(c, s);
        x[t] = r / 7.f;
        x[t + 1] = min(f, 7 - f) / 3.f;
        x[t + 2] = min(r, 7 - r) / 3.f;
        x[t + 3] = (r == 0);
        x[t + 4] = (r == 1);
        Bitboard att = p.attackers_to(s, p.pieces() ^ a);
        for (int j = 0; j < 2; ++j) {
            Color side = j ? ~c : c;
            Bitboard by = att & p.pieces(side);
            for (int k = 1; k <= 6; ++k)
                x[t + 4 + j * 6 + k] = bool(by & p.pieces(PieceType(k)));
            x[t + 17 + j] = popcount(by) / 4.f;
        }
        x[t + 19] = bool(p.blockers_for_king(c) & s);
    }
    return x;
}
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
inline void dataset() {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    string line;
    while (getline(cin, line)) {
        auto i = line.find('|');
        Position p;
        StateInfo st{};
        if (i == string::npos || p.set(line.substr(0, i), false, &st))
            throw runtime_error("bad sample");
        MoveList<ALL> moves(p);
        for (auto m : moves) {
            auto x = features(p, m);
            x[0] = uci(m) == line.substr(i + 1);
            cout.write(reinterpret_cast<char *>(x.data()), sizeof x);
        }
        Features end{};
        end[0] = -1;
        cout.write(reinterpret_cast<char *>(end.data()), sizeof end);
    }
}
