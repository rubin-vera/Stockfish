// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "leela.hpp"
#include "policy.hpp"
#include <chrono>
#include <atomic>
#include <syncstream>
#include <memory>
#include <span>

using Clock = chrono::steady_clock;
constexpr int MaxPly = 120, Mate = 30000, Inf = 31000;
constexpr int value[] = {0, 100, 320, 335, 505, 940, 0};
int early[16][64], late[16][64];
void initEval() {
    for (Color us : {WHITE, BLACK})
        for (int pt = 1; pt <= 6; pt++)
            for (int s = 0; s < 64; s++) {
                int f = s % 8, r = relative_rank(us, Square(s));
                int center = 14 - abs(2 * f - 7) - abs(2 * r - 7);
                int mg[] = {0,
                            5 * r + 2 * center,
                            5 * center - 14 * (r == 0),
                            3 * center,
                            2 * r + 14 * (r == 6),
                            center,
                            -4 * center + 24 * (r == 0 && (f == 6 || f == 2))};
                int eg[] = {0, 4 * r * r, 4 * center, 3 * center, 2 * r, center, 5 * center};
                int pc = make_piece(us, PieceType(pt)), sign = us == WHITE ? 1 : -1;
                early[pc][s] = sign * (value[pt] + mg[pt]);
                late[pc][s] = sign * (value[pt] + eg[pt]);
            }
}
int evaluate(const Position &p) {
    constexpr int phaseWeight[] = {0, 0, 1, 1, 2, 4, 0};
    int mg = 0, eg = 0, phase = 0;
    for (Bitboard bb = p.pieces(); bb;) {
        Square s = pop_lsb(bb);
        Piece pc = p.piece_on(s);
        mg += early[pc][s];
        eg += late[pc][s];
        phase += phaseWeight[type_of(pc)];
    }
    phase = min(24, phase);
    int score = (mg * phase + eg * (24 - phase)) / 24;
    for (Color c : {WHITE, BLACK}) {
        int bonus = 28 * (p.count<BISHOP>(c) >= 2);
        auto pawns = p.pieces(c, PAWN);
        auto files = pawns;
        files |= files >> 32;
        files |= files >> 16;
        files |= files >> 8;
        files &= 255;
        bonus -= 13 * (popcount(pawns) - popcount(files));
        bonus -= 10 * popcount(files & ~((files << 1) | (files >> 1)));
        score += c == WHITE ? bonus : -bonus;
    }
    return 10 + (p.side_to_move() == WHITE ? score : -score);
}
float rankMove(const Position &p, Move m) {
    auto x = features(p, m);
    float z[32];
    copy(bias, bias + 32, z);
    for (int i = 1; i < NF; i++)
        if (x[i] != 0)
            for (int j = 0; j < 32; j++)
                z[j] += x[i] * weights[i * 32 + j];
    float v = 0;
    for (int j = 0; j < 32; j++)
        v += max(0.f, z[j]) * head[j];
    return v;
}
enum Mode { Off, Light, Leela };
struct Limits {
    int depth = 96;
    uint64_t nodes = UINT64_MAX;
    int64_t ms = 0;
};
struct Entry {
    Key key = 0;
    Move move = Move::none();
    int16_t score = 0;
    int8_t depth = 0;
    enum Bound : uint8_t { Empty, Exact, Lower, Upper } bound = Empty;
};
int normalize(int v, int ply) {
    return v >= Mate - MaxPly ? v + ply : v <= -Mate + MaxPly ? v - ply : v;
}
struct Cache {
    Key key = 0;
    int size = 0;
    float scores[MAX_MOVES];
};
struct Line {
    Move m[MaxPly + 1];
    int len = 0;
    void update(Move a, const Line &child) {
        m[0] = a;
        len = child.len + 1;
        copy_n(child.m, child.len, m + 1);
    }
};
struct Search {
    Mode mode = Light;
    int threshold = 7;
    leela::Net net;
    vector<Entry> tt;
    vector<Cache> cache;
    int history[2][4096]{};
    Move killers[MaxPly][2]{};
    leela::Frame frames[MaxPly + 8];
    int root = 0;
    atomic<bool> stop{false};
    Clock::time_point start;
    Limits limits;
    uint64_t nodes = 0, qnodes = 0, evals = 0, calls = 0, hits = 0, cuts = 0;
    int sel = 0;
    Line pv[MaxPly + 1];
    Search() : cache(4096) { resize(32); }
    void resize(int mb) {
        size_t n = 1;
        while (2 * n * sizeof(Entry) <= size_t(mb) * 1024 * 1024)
            n *= 2;
        tt.assign(n, {});
    }
    void clear() {
        fill(tt.begin(), tt.end(), Entry{});
        for (auto &c : cache)
            c.size = 0;
        for (auto &h : history)
            fill(begin(h), end(h), 0);
        for (auto &k : killers)
            k[0] = k[1] = Move::none();
    }
    int64_t micros() const {
        return max<int64_t>(
            1, chrono::duration_cast<chrono::microseconds>(Clock::now() - start).count());
    }
    const float *policy(const Position &p, int ply, span<const Move> moves) {
        auto frame = frames + root + ply;
        Key key = p.key();
        if (mode == Leela) {
            key ^= Key(p.rule50_count()) * 0x9e3779b97f4a7c15ULL;
            for (int i = 0; i < min(8, root + ply + 1); i++)
                key = (key * 0x9e3779b97f4a7c15ULL) ^
                      (frame[-i].key + 0xd6e8feb86659fd93ULL + (key >> 17));
        }
        auto &c = cache[key & (cache.size() - 1)];
        if (c.size == int(moves.size()) && c.key == key) {
            hits++;
            return c.scores;
        }
        calls++;
        if (mode == Leela)
            net.forward(p, frame, root + ply + 1);
        c.key = key;
        c.size = 0;
        for (Move m : moves)
            c.scores[c.size++] = mode == Leela ? net.score(m, p.side_to_move()) : rankMove(p, m);
        return c.scores;
    }
    // One visit per call, including qsearch and TT hits. No double-counting at depth zero.
    int search(Position &p, int d, int alpha, int beta, int ply, bool allowNull = true) {
        auto &line = pv[ply];
        line.len = 0;
        if (stop || nodes >= limits.nodes ||
            (limits.ms && (nodes % 128 == 0) && micros() >= 1000 * limits.ms)) {
            stop = true;
            return 0;
        }
        ++nodes;
        sel = max(sel, ply);
        bool q = d <= 0, check = bool(p.checkers()), wide = beta - alpha > 1;
        if (q)
            qnodes++;
        if (ply && (p.is_draw(ply) || (popcount(p.pieces()) <= 3 && !p.pieces(PAWN, ROOK, QUEEN))))
            return 0;
        Move storage[MAX_MOVES];
        // At quiet leaves avoid enumerating legal quiet moves if a capture
        // or a legal king step already proves this isn't stalemate.
        bool capturesOnly =
            q && !check &&
            !(p.pieces(p.side_to_move(), PAWN) & (p.side_to_move() == WHITE ? Rank7BB : Rank2BB));
        Move *end = capturesOnly ? generate<CAPTURES>(p, storage) : generate<ALL>(p, storage);
        span<const Move> list(storage, end);
        if (list.empty()) {
            if (!capturesOnly)
                return check ? ply - Mate : 0;
            Bitboard steps = Attacks::attacks_bb(KING, p.square<KING>(p.side_to_move())) &
                             ~p.pieces(p.side_to_move()) & ~p.threats_by(ALL_PIECES);
            if (!steps && generate<QUIETS>(p, storage) == storage)
                return 0;
        }
        if (ply == MaxPly) {
            evals++;
            return evaluate(p);
        }
        int original = alpha, best = -Inf;
        Key key = p.key();
        auto &e = tt[key & (tt.size() - 1)];
        Move hash = Move::none();
        if (!q && e.bound && e.key == key) {
            hash = e.move;
            int score = normalize(e.score, -ply);
            if (!wide && e.depth >= d && p.rule50_count() < 90 &&
                (e.bound == Entry::Exact ||
                 (e.bound == Entry::Lower ? score >= beta : score <= alpha))) {
                cuts++;
                return score;
            }
        }
        if (q && !check) {
            ++evals;
            best = evaluate(p);
            if (best >= beta)
                return best;
            alpha = max(alpha, best);
        }
        // Keep ancestor frames for the 112-plane encoding, including shallow root iterations.
        if (mode == Leela && (d >= threshold || !ply))
            frames[root + ply].set(p);
        StateInfo st;
        if (!q && !wide && allowNull && !check && d >= 4 && abs(beta) < Mate - MaxPly &&
            p.non_pawn_material(p.side_to_move()) && (++evals, evaluate(p) >= beta)) {
            p.do_null_move(st);
            int v = -search(p, d - 3 - d / 5, -beta, 1 - beta, ply + 1, false);
            p.undo_null_move();
            if (stop)
                return 0;
            if (v >= beta && v < Mate - MaxPly)
                return v;
        }
        const float *prior = nullptr;
        if (!q && mode != Off && (ply == 0 || d >= threshold) && list.size() > 1)
            prior = policy(p, ply, list);
        struct Candidate {
            Move m;
            int order;
            bool quiet;
        };
        Candidate a[MAX_MOVES];
        int n = 0, i = 0;
        auto &h = history[p.side_to_move()];
        for (Move m : list) {
            bool promo = m.type_of() == PROMOTION, quiet = !promo && !p.capture(m);
            if (q && !check && (quiet || (!promo && !p.see_ge(m, 0) && !p.gives_check(m))))
                continue;
            int score;
            if (m == hash)
                score = 1000000;
            else if (prior) {
                float logit = prior[i];
                score = clamp(int(1000 * clamp(logit, -80.f, 80.f)), -80000, 80000) +
                        (quiet ? h[m.raw() & 4095] / 8 : (p.see_ge(m, 1) ? 2500 : 0));
            } else if (!quiet) {
                int victim =
                    m.type_of() == EN_PASSANT ? 100 : value[type_of(p.piece_on(m.to_sq()))];
                score = (promo || q || p.see_ge(m) ? 40000 : -30000) + victim * 10 -
                        value[type_of(p.moved_piece(m))] +
                        (promo ? value[m.promotion_type()] * 10 : 0);
            } else
                score = m == killers[ply][0]   ? 25000
                        : m == killers[ply][1] ? 24000
                                               : h[m.raw() & 4095];
            a[n++] = {m, score, quiet};
            ++i;
        }
        Move bm = Move::none();
        for (int j = 0; j < n; j++) {
            int k = j;
            for (int t = j + 1; t < n; t++)
                if (a[t].order > a[k].order)
                    k = t;
            swap(a[k], a[j]);
            Move m = a[j].m;
            p.do_move(m, st);
            int next = q ? 0 : d - 1;
            int v;
            if (!j || q)
                v = -search(p, next, -beta, -alpha, ply + 1);
            else {
                int r = (d >= 3 && j >= 3 && a[j].quiet && !check && !p.checkers())
                            ? 1 + int(j >= 10 && d >= 5) + int(j >= 20 && d >= 7)
                            : 0;
                v = -search(p, next - r, -alpha - 1, -alpha, ply + 1);
                if (r && v > alpha && !stop)
                    v = -search(p, next, -alpha - 1, -alpha, ply + 1);
                if (wide && v > alpha && v < beta && !stop)
                    v = -search(p, next, -beta, -alpha, ply + 1);
            }
            p.undo_move(m);
            if (stop)
                return 0;
            if (v > best) {
                best = v;
                bm = m;
            }
            if (v > alpha) {
                alpha = v;
                line.update(m, pv[ply + 1]);
            }
            if (v >= beta) {
                if (!q && a[j].quiet) {
                    auto &kk = killers[ply];
                    if (m != kk[0]) {
                        kk[1] = kk[0];
                        kk[0] = m;
                    }
                    auto learn = [&](Move move, int bonus) {
                        int &z = h[move.raw() & 4095];
                        z += bonus - z * abs(bonus) / 16384;
                    };
                    int bonus = min(1500, 20 * d * d);
                    learn(m, bonus);
                    for (int t = 0; t < j; t++)
                        if (a[t].quiet)
                            learn(a[t].m, -bonus / 2);
                }
                break;
            }
        }
        if (!q && (!e.bound || e.key != key || e.depth <= d || wide))
            e = {key, bm, int16_t(normalize(best, ply)), int8_t(d),
                 best >= beta       ? Entry::Lower
                 : best <= original ? Entry::Upper
                                    : Entry::Exact};
        return best;
    }
    void go(Position &p, Limits l) {
        limits = l;
        start = Clock::now();
        nodes = qnodes = evals = calls = hits = cuts = sel = 0;
        for (auto &h : history)
            for (auto &v : h)
                v /= 2;
        MoveList<ALL> legal(p);
        Move best = legal.size() ? *legal.begin() : Move::none();
        int previous = 0;
        for (int d = 1; d <= l.depth; d++) {
            int margin = d >= 5 ? 35 : Inf;
            int score;
            while (true) {
                int a = max(-Inf, previous - margin), b = min(Inf, previous + margin);
                score = search(p, d, a, b, 0);
                if (stop || (score > a && score < b))
                    break;
                margin *= 3;
            }
            if (stop)
                break;
            previous = score;
            if (pv[0].len)
                best = pv[0].m[0];
            auto us = micros();
            osyncstream out(cout);
            out << "info depth " << d << " seldepth " << sel << " score ";
            if (abs(score) >= Mate - MaxPly)
                out << "mate " << (score < 0 ? -1 : 1) * ((Mate - abs(score) + 1) / 2);
            else
                out << "cp " << score;
            out << " nodes " << nodes << " nps " << nodes * 1000000 / us << " time " << us / 1000
                << " pv";
            for (int i = 0; i < pv[0].len; i++)
                out << " " << uci(pv[0].m[i]);
            out << endl;
            if (!best || abs(score) >= Mate - MaxPly || nodes >= l.nodes ||
                (l.ms && us >= l.ms * 1000))
                break;
        }
        auto us = micros();
        osyncstream(cout) << "info string nodes " << nodes << " qnodes " << qnodes << " evals "
                          << evals << " policy_calls " << calls << " policy_hits " << hits
                          << " tt_cuts " << cuts << " us " << us << " nps " << nodes * 1000000 / us
                          << "\nbestmove " << uci(best) << endl;
    }
};
