// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ab.hpp"
// Eighth-bit units. Each iterative pass adds two bits of path budget.
// Tactical moves and evasions spend at most one iteration's budget.
struct ProbabilityDepth {
    static constexpr bool variable = true;
    static constexpr int step = 16;
    static int cost(float prior, bool tactical) {
        int cost = lround(-8 * log2(max(prior, 1e-12f)));
        return clamp(cost, 4, tactical ? step : 40);
    }
};
using Prob = PVS<ProbabilityDepth>;
