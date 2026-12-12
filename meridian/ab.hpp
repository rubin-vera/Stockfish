// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "search.hpp"
struct FixedDepth {
    static constexpr bool variable = false;
    static constexpr int step = 1;
    static int cost(float, bool) { return 1; }
};
template <class Rule> struct PVS : Search {
    using Search::Search;
    int iteration(Position &p, int depth, int previous) override {
        int margin = depth >= 5 ? 35 : Inf;
        while (true) {
            int a = max(-Inf, previous - margin), b = min(Inf, previous + margin);
            int score = search(p, Rule::step * depth, a, b, 0);
            if (stop || (score > a && score < b))
                return score;
            margin *= 3;
        }
    }
    // One visit per call, including qsearch and TT hits. No double-counting at depth zero.
    int search(Position &p, int d, int alpha, int beta, int ply, bool allowNull = true) {
        auto &line = pv[ply];
        line.len = 0;
        if (!visit(ply))
            return 0;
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
        int original = alpha, best = -Inf;
        Key key = fingerprint(p, ply);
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
        const auto &prediction =
            evaluate(p, ply, q || ply == MaxPly ? span<const Move>{} : list, key);
        if (stop)
            return 0;
        int stand = cp(prediction.value);
        if (ply == MaxPly)
            return stand;
        if (q && !check) {
            best = stand;
            if (best >= beta)
                return best;
            alpha = max(alpha, best);
        }
        // Copy before recursion can evict a cache slot.
        float prior[MAX_MOVES], probs[MAX_MOVES]{};
        if (!q) {
            copy_n(prediction.scores, list.size(), prior);
            if constexpr (Rule::variable)
                probabilities(prediction, probs);
        }
        StateInfo st;
        if (!Rule::variable && !wide && allowNull && !check && d >= 4 &&
            abs(beta) < Mate - MaxPly && p.non_pawn_material(p.side_to_move()) && stand >= beta) {
            p.do_null_move(st);
            int v = -search(p, d - 3 - d / 5, -beta, 1 - beta, ply + 1, false);
            p.undo_null_move();
            if (stop)
                return 0;
            if (v >= beta && v < Mate - MaxPly)
                return v;
        }
        struct Candidate {
            Move m;
            int order;
            bool quiet;
            int cost;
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
            else if (!q) {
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
            a[n++] = {m, score, quiet,
                      q ? 1 : Rule::cost(probs[i], !quiet || check || p.gives_check(m))};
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
            int next = q ? 0 : d - a[j].cost;
            int v;
            if (!j || q)
                v = -search(p, next, -beta, -alpha, ply + 1);
            else {
                int r =
                    (!Rule::variable && d >= 3 && j >= 3 && a[j].quiet && !check && !p.checkers())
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
                    int bonus = min(1500, 20 * max(1, d / Rule::step) * max(1, d / Rule::step));
                    learn(m, bonus);
                    for (int t = 0; t < j; t++)
                        if (a[t].quiet)
                            learn(a[t].m, -bonus / 2);
                }
                break;
            }
        }
        if (!q && (!e.bound || e.key != key || e.depth <= d || wide))
            e = {key, bm, int16_t(normalize(best, ply)), int16_t(d),
                 best >= beta       ? Entry::Lower
                 : best <= original ? Entry::Upper
                                    : Entry::Exact};
        return best;
    }
};
using AB = PVS<FixedDepth>;
