// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "features.hpp"
#include <span>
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

struct Backend {
    virtual ~Backend() = default;
    // History ends at the current position. Return side-to-move value in [-1,1].
    // An empty move span requests only the value.
    virtual float infer(const Position &, span<const Frame>, span<const Move>, float *logits) = 0;
};
