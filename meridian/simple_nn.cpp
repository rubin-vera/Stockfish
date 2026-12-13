// SPDX-License-Identifier: GPL-3.0-or-later
#include "inference/kernel.hpp"
#include "position.h"
#include <cstdlib>

// Single search thread. Keep the older Stockfish types in their own executable.
Value neuralValue(const Position& p) {
    static const bool loaded = [] {
        const char* path = std::getenv("MERIDIAN_MODEL");
        std::ifstream f(path ? path : "tiny.mrd", std::ios::binary);
        char magic[4];
        if (!f.read(magic,4) || std::string(magic,4)!="MRD2" ||
            !f.read(reinterpret_cast<char*>(&tiny::net),sizeof(tiny::net)) || f.peek()!=EOF)
            throw std::runtime_error("Set MERIDIAN_MODEL to the path of tiny.mrd");
        tiny::fast::prepare();
        return true;
    }();
    (void)loaded;
    tiny::Input x{};
    Color us = p.side_to_move();
    auto state = p.neuralState();
    for (int h=0; h<8 && state; ++h, state=state->previous)
        for (int s=0; s<64; ++s) {
            Piece pc = Piece(state->neuralBoard[s]);
            auto dst = x.f[relative_square(us,Square(s))]+13*h;
            if (pc) dst[(color_of(pc)==us ? 0 : 6)+type_of(pc)-1]=1;
            dst[12] = state->repetition!=0;
        }
    for (auto& row : x.f) {
        row[104]=p.can_castle(us & QUEEN_SIDE);
        row[105]=p.can_castle(us & KING_SIDE);
        row[106]=p.can_castle((~us) & QUEEN_SIDE);
        row[107]=p.can_castle((~us) & KING_SIDE);
        row[108]=us==BLACK;
        row[109]=p.neuralState()->rule50;
        row[111]=1;
    }
    tiny::fast::inputs[0].encode(x);
    tiny::Worker<1,0> worker;
    worker.run(0);
    float v = std::clamp(worker.out[0].value,-.99999f,.99999f);
    int cp = std::lround(400*std::atanh(v));
    return Value(std::lround(cp*int(PawnValueEg)/100.0));
}
