#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "bitboard.h"
#include "position.h"

namespace Stockfish::TinyRL {

constexpr int Inputs = 768;
constexpr int Width  = 128;
constexpr int Scale  = 600;

struct Model {
    std::array<std::array<float, Width>, Inputs> input;
    std::array<float, Width> inputBias;
    std::array<std::array<float, Width>, Width> hiddenByInput;
    std::array<float, Width> hiddenBias;
    std::array<float, Width> output;
    float outputBias;

    Model() {
        const char* path = std::getenv("STOCKFISH_RL_WEIGHTS");
        std::ifstream file(path ? path : "", std::ios::binary);
        char magic[8] = {};
        auto read = [&](auto& block) {
            file.read(reinterpret_cast<char*>(&block), sizeof(block));
        };
        read(magic);
        read(input);
        read(inputBias);
        std::array<std::array<float, Width>, Width> hiddenOnDisk;
        read(hiddenOnDisk);
        read(hiddenBias);
        read(output);
        read(outputBias);
        if (!file || std::string(magic, sizeof(magic)) != "SFRL128!" || file.peek() != EOF)
        {
            std::cerr << "Invalid STOCKFISH_RL_WEIGHTS (expected a SFRL128 checkpoint)\n";
            std::exit(EXIT_FAILURE);
        }
        for (int out = 0; out < Width; ++out)
            for (int in = 0; in < Width; ++in)
                hiddenByInput[in][out] = hiddenOnDisk[out][in];
    }

    struct PerspectiveCache {
        std::array<Bitboard, 12> previous{};
        std::array<float, Width> activation{};
        unsigned remaining = 0;
    };

    std::array<float, Width> incremental(const Position& pos, bool flipped) const {
        static thread_local std::array<PerspectiveCache, 2> caches;
        auto& cache = caches[flipped];
        const bool refresh = cache.remaining == 0;
        if (refresh)
        {
            cache.previous.fill(0);
            cache.activation = inputBias;
            cache.remaining = 256;
        }
        --cache.remaining;

        for (int group = 0; group < 12; ++group)
        {
            const auto color = group < 6 ? WHITE : BLACK;
            const auto type = PieceType(group % 6 + 1);
            const Bitboard current = pos.pieces(color, type);
            Bitboard changed = current ^ cache.previous[group];
            cache.previous[group] = current;
            const int featureGroup = (group + (flipped ? 6 : 0)) % 12;
            const int offset = 64 * featureGroup;
            while (changed)
            {
                const Square square = pop_lsb(changed);
                const auto& row = input[offset + (int(square) ^ (flipped ? 56 : 0))];
                const float sign = (current & (Bitboard(1) << int(square))) ? 1.0f : -1.0f;
                for (int i = 0; i < Width; ++i)
                    cache.activation[i] += sign * row[i];
            }
        }
        return cache.activation;
    }

    std::array<float, Width> full_refresh(const Position& pos, bool flipped) const {
        auto       first   = inputBias;
        Bitboard   pieces  = pos.pieces();

        while (pieces)
        {
            Square square = pop_lsb(pieces);
            Piece  piece  = pos.piece_on(square);
            int    group  = (int(color_of(piece) == BLACK) ^ flipped) * 6
                        + int(type_of(piece)) - 1;
            int feature = 64 * group + (int(square) ^ (flipped ? 56 : 0));
            for (int i = 0; i < Width; ++i)
                first[i] += input[feature][i];
        }

        return first;
    }

    Value evaluate(const Position& pos) const {
        static const bool useFullRefresh = std::getenv("STOCKFISH_RL_FULL_REFRESH") != nullptr;
        const bool flipped = pos.side_to_move() == BLACK;
        auto first = useFullRefresh ? full_refresh(pos, flipped) : incremental(pos, flipped);

        for (float& x : first)
            x = std::clamp(x, 0.0f, 1.0f);

        // Adjacent outputs are independent, so the inner loop can use SIMD
        // without changing the input summation order for each output.
        std::array<float, Width> sums{};
        for (int in = 0; in < Width; ++in)
        {
            const float activation = first[in];
            if (activation == 0.0f)
                continue;
            const auto& row = hiddenByInput[in];
            for (int out = 0; out < Width; ++out)
                sums[out] += activation * row[out];
        }

        float score = outputBias;
        for (int out = 0; out < Width; ++out)
            score += std::clamp(sums[out] + hiddenBias[out], 0.0f, 1.0f) * output[out];
        return Value(std::lround(Scale * std::clamp(score, -3.0f, 3.0f)));
    }
};

inline Value evaluate(const Position& pos) {
    static const Model model;
    return model.evaluate(pos);
}

}

