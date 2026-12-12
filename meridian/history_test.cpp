// SPDX-License-Identifier: GPL-3.0-or-later
// Regression check for revisiting siblings in the upper PUCT tree.
// Link with board.o, attacks.o and movegen.o, without a neural model.
#include "hybrid.hpp"

struct HistoryCheck final : Backend {
    unsigned checked = 0;
    float infer(const Position &p, span<const Frame> history, span<const Move> legal,
                float *scores) override {
        auto st = p.state();
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            if (!st || it->key != (st->key ^ (st->repetition ? 0x8116fd321788f0caULL : 0)))
                throw runtime_error("wrong ancestor in neural history");
            st = st->previous;
        }
        if (history.size() >= 3)
            ++checked;
        fill_n(scores, legal.size(), 0.f);
        return 0;
    }
};

int main() {
    Attacks::init();
    Position::init();
    Position p;
    StateInfo state{};
    if (auto err = p.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false, &state))
        throw *err;
    HistoryCheck backend;
    Hybrid search(backend, 1);
    search.frames[0].set(p);
    search.go(p, Limits{.depth = 5});
    if (backend.checked < 100 || search.simulations != 240 || search.frontiers != 240)
        throw runtime_error("insufficient branch coverage");
    cout << "History check passed" << endl;
}
