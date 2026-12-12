// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ab.hpp"
#include <bit>
// A two-ply PUCT tree allocates full-window AB probes. Only completed
// probes are backed up, always in the selecting player's perspective.
struct Hybrid final : AB {
    using AB::AB;
    struct Node;
    struct Edge {
        Move move;
        float prior;
        uint64_t visits = 0;
        double sum = 0;
        unique_ptr<Node> child;
        double mean() const { return visits ? sum / visits : 0; }
    };
    struct Node {
        vector<Edge> edges;
        uint64_t visits = 0;
        Edge &select() {
            double factor = 1.6 * sqrt(1. + visits);
            auto u = [&](const Edge &e) { return e.mean() + factor * e.prior / (1. + e.visits); };
            return *max_element(edges.begin(), edges.end(),
                                [&](auto &a, auto &b) { return u(a) < u(b); });
        }
        Edge &favorite() {
            return *max_element(edges.begin(), edges.end(), [](auto &a, auto &b) {
                return a.visits == b.visits ? a.mean() < b.mean() : a.visits < b.visits;
            });
        }
    };
    Node tree;
    void begin() override { tree = Node{}; }
    double descend(Node &node, Position &p, int ply) {
        if (!visit(ply))
            return 0;
        if (ply && p.is_draw(ply))
            return 0;
        // Re-entering a previously expanded branch must refresh the history
        // slot too. The last simulation may have selected a sibling.
        auto key = fingerprint(p, ply);
        if (node.edges.empty()) {
            MoveList<ALL> list(p);
            if (!list.size())
                return p.checkers() ? -1. : 0.;
            auto &c = evaluate(p, ply, {list.begin(), list.size()}, key);
            if (stop)
                return 0;
            float prob[MAX_MOVES];
            probabilities(c, prob);
            int i = 0;
            for (auto m : list)
                node.edges.push_back({m, prob[i++]});
        }
        auto &edge = node.select();
        StateInfo st;
        p.do_move(edge.move, st);
        double result;
        if (!ply) {
            if (!edge.child)
                edge.child = make_unique<Node>();
            result = -descend(*edge.child, p, 1);
        } else {
            // Revisit popular lines at increasingly deep AB horizons.
            int depth = min(90, int(bit_width(edge.visits + 1)) - 1);
            int score = search(p, depth, -Inf, Inf, 2);
            if (!stop)
                ++frontiers;
            result = -tanh(score / 400.);
        }
        p.undo_move(edge.move);
        if (!stop) {
            node.visits++;
            edge.visits++;
            edge.sum += result;
        }
        return result;
    }
    int iteration(Position &p, int depth, int previous) override {
        // Full root sweep provides a legal fallback and catches mates in one.
        if (depth == 1)
            return AB::iteration(p, 1, previous);
        uint64_t count = uint64_t(16) << min(24, depth - 2);
        uint64_t last = evals, stale = 0;
        for (uint64_t i = 0; i < count; i++) {
            descend(tree, p, 0);
            if (stop)
                return previous;
            ++simulations;
            // Terminal-only trees can exhaust all fresh evaluations.
            stale = evals == last ? stale + 1 : 0;
            last = evals;
            if (stale >= 4096 && limits.queries != UINT64_MAX) {
                stop = true;
                return previous;
            }
        }
        auto &edge = tree.favorite();
        pv[0].m[0] = edge.move;
        pv[0].len = 1;
        if (edge.child && !edge.child->edges.empty()) {
            pv[0].m[1] = edge.child->favorite().move;
            pv[0].len = 2;
        }
        return cp(float(edge.mean()));
    }
};
