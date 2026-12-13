// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "search.hpp"

// One simulation consumes one node. No AB probes, rollouts or tree reuse.
struct Puct final : Search {
    using Search::Search;
    struct Node {
        Move move = Move::none();
        float prior = 0;
        uint64_t visits = 0;
        double sum = 0; // side to move at this node
        vector<Node> children;
        double mean() const { return visits ? sum / visits : 0; }
    };
    Node tree;
    void begin() override { tree = Node{}; pv[0].len = 0; }

    double simulate(Node &n, Position &p, int ply) {
        if (ply && p.is_draw(ply)) return 0;
        auto key = fingerprint(p, ply); // refresh history even on traversal
        if (n.children.empty()) {
            MoveList<ALL> list(p);
            if (!list.size()) return p.checkers() ? -1 : 0;
            if (ply == MaxPly) return evaluate(p, ply, {}, key).value;
            auto &c = evaluate(p, ply, {list.begin(), list.size()}, key);
            float prob[MAX_MOVES];
            probabilities(c, prob);
            n.children.reserve(list.size());
            int i = 0;
            for (auto move : list) {
                auto &child = n.children.emplace_back();
                child.move = move;
                child.prior = prob[i++];
            }
            return c.value;
        }
        const double factor = 1.6 * sqrt(double(n.visits));
        const double fpu = n.mean() - 0.2;
        auto score = [&](const Node &c) {
            return (c.visits ? -c.mean() : fpu) + factor*c.prior/(1+c.visits);
        };
        Node *best = &n.children.front();
        for (auto &c : n.children)
            if (score(c) > score(*best)) best = &c;
        StateInfo state;
        p.do_move(best->move, state);
        sel = max(sel, ply+1);
        double v = simulate(*best, p, ply+1);
        p.undo_move(best->move);
        best->sum += v;
        ++best->visits;
        return -v;
    }

    int iteration(Position &p, int d, int) override {
        // UCI depth indexes doubling simulation budgets. Keep partial batches.
        uint64_t target = uint64_t(1) << min(d, 62);
        while (simulations < target && visit(0)) {
            tree.sum += simulate(tree, p, 0);
            ++tree.visits;
            ++simulations;
            if (tree.children.empty()) return p.checkers() ? -Mate : 0;
        }
        Node *n = &tree;
        pv[0].len = 0;
        while (!n->children.empty()) {
            n = &*max_element(n->children.begin(), n->children.end(), [](auto &a, auto &b) {
                return a.visits == b.visits ? a.prior < b.prior : a.visits < b.visits;
            });
            if (!n->visits && pv[0].len) break;
            pv[0].m[pv[0].len++] = n->move;
        }
        return cp(tree.mean());
    }
};
