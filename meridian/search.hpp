// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "backend.hpp"
#include <chrono>
#include <atomic>
#include <syncstream>
#include <memory>
#include <span>

using Clock = chrono::steady_clock;
constexpr int MaxPly = 120, Mate = 30000, Inf = 31000;
constexpr int value[] = {0, 100, 320, 335, 505, 940, 0};
struct Limits {
    int depth = 96;
    uint64_t nodes = UINT64_MAX, queries = UINT64_MAX;
    int64_t ms = 0;
};
struct Entry {
    Key key = 0;
    Move move = Move::none();
    int16_t score = 0;
    int16_t depth = 0;
    enum Bound : uint8_t { Empty, Exact, Lower, Upper } bound = Empty;
};
int normalize(int v, int ply) {
    return v >= Mate - MaxPly ? v + ply : v <= -Mate + MaxPly ? v - ply : v;
}
struct Cache {
    Key key = 0;
    int size = 0;
    float value = 0;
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
    Backend &backend;
    virtual ~Search() = default;
    virtual void begin() {}
    virtual int iteration(Position &, int depth, int previous) = 0;
    uint64_t simulations = 0, frontiers = 0;
    vector<Entry> tt;
    vector<Cache> cache;
    int history[2][4096]{};
    Move killers[MaxPly][2]{};
    Frame frames[MaxPly + 8];
    int root = 0;
    atomic<bool> stop{false};
    Clock::time_point start;
    Limits limits;
    uint64_t nodes = 0, qnodes = 0, evals = 0, calls = 0, hits = 0, cuts = 0;
    int sel = 0;
    Line pv[MaxPly + 1];
    explicit Search(Backend &nn, int mb) : backend(nn), cache(8192) { resize(mb); }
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
            fill(std::begin(h), end(h), 0);
        for (auto &k : killers)
            k[0] = k[1] = Move::none();
    }
    int64_t micros() const {
        return max<int64_t>(
            1, chrono::duration_cast<chrono::microseconds>(Clock::now() - start).count());
    }
    bool visit(int ply) {
        if (stop || evals >= limits.queries || nodes >= limits.nodes ||
            (limits.ms && micros() >= 1000 * limits.ms)) {
            stop = true;
            return false;
        }
        ++nodes;
        sel = max(sel, ply);
        return true;
    }
    Key fingerprint(const Position &p, int ply) {
        auto f = frames + root + ply;
        f->set(p);
        Key key = p.rule50_count() + 1;
        for (int i = 0; i < min(8, root + ply + 1); i++)
            key = (key * 0x9e3779b97f4a7c15ULL) ^ (f[-i].key + 0xd6e8feb86659fd93ULL + (key >> 17));
        return key;
    }
    // Store -1 for a value-only entry and 0 for an unused cache slot.
    const Cache &evaluate(const Position &p, int ply, span<const Move> moves, Key key) {
        auto &c = cache[key & (cache.size() - 1)];
        if (c.size && c.key == key && (moves.empty() || c.size == int(moves.size()))) {
            ++hits;
            return c;
        }
        if (evals >= limits.queries) {
            stop = true;
            return c;
        }
        ++evals;
        calls += !moves.empty();
        c.value = backend.infer(
            p, {frames + max(0, root + ply - 7), size_t(min(8, root + ply + 1))}, moves, c.scores);
        c.key = key;
        c.size = moves.empty() ? -1 : int(moves.size());
        return c;
    }
    static int cp(float v) { return lround(400 * atanh(clamp(v, -.99999f, .99999f))); }
    static void probabilities(const Cache &c, float *prob) {
        float peak = *max_element(c.scores, c.scores + c.size), total = 0;
        for (int i = 0; i < c.size; i++)
            total += (prob[i] = exp(c.scores[i] - peak));
        for (int i = 0; i < c.size; i++)
            prob[i] /= total;
    }
    void go(Position &p, Limits l) {
        limits = l;
        start = Clock::now();
        begin();
        simulations = frontiers = 0;
        nodes = qnodes = evals = calls = hits = cuts = sel = 0;
        for (auto &h : history)
            for (auto &v : h)
                v /= 2;
        MoveList<ALL> legal(p);
        Move best = legal.size() ? *legal.begin() : Move::none();
        int previous = 0;
        for (int d = 1; d <= l.depth; d++) {
            int score = iteration(p, d, previous);
            if (stop) {
                if (simulations && !frontiers && pv[0].len)
                    best = pv[0].m[0];
                break;
            }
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
                          << evals << " simulations " << simulations << " frontiers " << frontiers
                          << " policy_calls " << calls << " nn_hits " << hits << " tt_cuts " << cuts
                          << " us " << us << " nps " << nodes * 1000000 / us << "\nbestmove "
                          << uci(best) << endl;
    }
};
