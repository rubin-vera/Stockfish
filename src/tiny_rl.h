#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#if defined(__AVX2__)
    #include <immintrin.h>
#endif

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
#if defined(__AVX2__)
    std::array<std::array<std::int8_t, Width>, Width> hiddenInt8;
    std::array<float, Width> hiddenInt8Scale;
#endif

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
#if defined(__AVX2__)
        for (int out = 0; out < Width; ++out)
        {
            float largest = 0.0f;
            for (float weight : hiddenOnDisk[out])
                largest = std::max(largest, std::abs(weight));

            hiddenInt8Scale[out] = largest / (127.0f * 127.0f);
            for (int in = 0; in < Width; ++in)
                hiddenInt8[out][in] = largest == 0.0f ? 0 : static_cast<std::int8_t>(
                    std::lround(127.0f * (hiddenOnDisk[out][in] / largest)));
        }
#endif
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

    void accumulate_hidden(const std::array<float, Width>& first,
                           std::array<float, Width>& sums) const {
#if defined(__AVX2__)
        std::array<int, Width> active{};
        int count = 0;
        for (int in = 0; in < Width; ++in)
            if (first[in] != 0.0f)
                active[count++] = in;

        // Keep 64 output sums in registers while visiting nonzero inputs.
        for (int out = 0; out < Width; out += 64)
        {
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            __m256 sum2 = _mm256_setzero_ps();
            __m256 sum3 = _mm256_setzero_ps();
            __m256 sum4 = _mm256_setzero_ps();
            __m256 sum5 = _mm256_setzero_ps();
            __m256 sum6 = _mm256_setzero_ps();
            __m256 sum7 = _mm256_setzero_ps();
            for (int i = 0; i < count; ++i)
            {
                const int in = active[i];
                const float* row = hiddenByInput[in].data() + out;
                const __m256 x = _mm256_set1_ps(first[in]);
                sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(x, _mm256_loadu_ps(row + 0)));
                sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(x, _mm256_loadu_ps(row + 8)));
                sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(x, _mm256_loadu_ps(row + 16)));
                sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(x, _mm256_loadu_ps(row + 24)));
                sum4 = _mm256_add_ps(sum4, _mm256_mul_ps(x, _mm256_loadu_ps(row + 32)));
                sum5 = _mm256_add_ps(sum5, _mm256_mul_ps(x, _mm256_loadu_ps(row + 40)));
                sum6 = _mm256_add_ps(sum6, _mm256_mul_ps(x, _mm256_loadu_ps(row + 48)));
                sum7 = _mm256_add_ps(sum7, _mm256_mul_ps(x, _mm256_loadu_ps(row + 56)));
            }
            _mm256_storeu_ps(sums.data() + out + 0, sum0);
            _mm256_storeu_ps(sums.data() + out + 8, sum1);
            _mm256_storeu_ps(sums.data() + out + 16, sum2);
            _mm256_storeu_ps(sums.data() + out + 24, sum3);
            _mm256_storeu_ps(sums.data() + out + 32, sum4);
            _mm256_storeu_ps(sums.data() + out + 40, sum5);
            _mm256_storeu_ps(sums.data() + out + 48, sum6);
            _mm256_storeu_ps(sums.data() + out + 56, sum7);
        }
#else
        // Adjacent outputs are independent, so the inner loop can use SIMD
        // without changing the input summation order for each output.
        for (int in = 0; in < Width; ++in)
        {
            const float activation = first[in];
            if (activation == 0.0f)
                continue;
            const auto& row = hiddenByInput[in];
            for (int out = 0; out < Width; ++out)
                sums[out] += activation * row[out];
        }
#endif
    }

#if defined(__AVX2__)
    void accumulate_hidden_int8(const std::array<float, Width>& first,
                                std::array<float, Width>& sums) const {
        std::array<std::uint8_t, Width> activations;
        const __m256 scale = _mm256_set1_ps(127.0f);
        for (int in = 0; in < Width; in += 16)
        {
            const auto a = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(first.data() + in)));
            const auto b = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(first.data() + in + 8)));
            const auto low = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            const auto high = _mm_packs_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(activations.data() + in),
                             _mm_packus_epi16(low, high));
        }

        const auto load = [](const auto* bytes) {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes));
        };
        const __m256i a0 = load(activations.data());
        const __m256i a1 = load(activations.data() + 32);
        const __m256i a2 = load(activations.data() + 64);
        const __m256i a3 = load(activations.data() + 96);
        const __m256i ones = _mm256_set1_epi16(1);
        const auto dot = [&](const __m256i a, const std::int8_t* weights) {
            // 2 * 127 * 127 fits in int16, so maddubs cannot saturate.
            return _mm256_madd_epi16(_mm256_maddubs_epi16(a, load(weights)), ones);
        };
        for (int out = 0; out < Width; ++out)
        {
            const auto* row = hiddenInt8[out].data();
            const auto sum = _mm256_add_epi32(
                _mm256_add_epi32(dot(a0, row), dot(a1, row + 32)),
                _mm256_add_epi32(dot(a2, row + 64), dot(a3, row + 96)));
            auto lanes = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            lanes = _mm_hadd_epi32(lanes, lanes);
            lanes = _mm_hadd_epi32(lanes, lanes);
            sums[out] = static_cast<float>(_mm_cvtsi128_si32(lanes)) * hiddenInt8Scale[out];
        }
    }
#endif

    struct Profile {
        using Clock = std::chrono::steady_clock;
        std::uint64_t calls = 0;
        std::uint64_t samples = 0;
        Clock::duration firstLayer{};
        Clock::duration denseAndOutput{};

        ~Profile() {
            if (samples == 0)
                return;
            using Nanoseconds = std::chrono::duration<double, std::nano>;
            std::fprintf(stderr,
                         "TinyRL profile: calls=%llu samples=%llu first_layer_ns=%.1f "
                         "dense_and_output_ns=%.1f\n",
                         static_cast<unsigned long long>(calls),
                         static_cast<unsigned long long>(samples),
                         Nanoseconds(firstLayer).count() / samples,
                         Nanoseconds(denseAndOutput).count() / samples);
        }
    };

    template<bool Sample>
    Value evaluate_position(const Position& pos, bool useFullRefresh, Profile* profile) const {
        Profile::Clock::time_point start, afterFirst;
        if constexpr (Sample)
            start = Profile::Clock::now();
        const bool flipped = pos.side_to_move() == BLACK;
        auto first = useFullRefresh ? full_refresh(pos, flipped) : incremental(pos, flipped);

        if constexpr (Sample)
            afterFirst = Profile::Clock::now();
        for (float& x : first)
            x = std::clamp(x, 0.0f, 1.0f);

        std::array<float, Width> sums{};
#if defined(__AVX2__)
        static const bool useInt8 = std::getenv("STOCKFISH_RL_INT8") != nullptr;
        if (useInt8)
            accumulate_hidden_int8(first, sums);
        else
#endif
            accumulate_hidden(first, sums);

        float score = outputBias;
        for (int out = 0; out < Width; ++out)
            score += std::clamp(sums[out] + hiddenBias[out], 0.0f, 1.0f) * output[out];
        const Value value = Value(std::lround(Scale * std::clamp(score, -3.0f, 3.0f)));
        if constexpr (Sample)
        {
            profile->firstLayer += afterFirst - start;
            profile->denseAndOutput += Profile::Clock::now() - afterFirst;
            ++profile->samples;
        }
        return value;
    }

    Value evaluate(const Position& pos) const {
        static const bool useFullRefresh = std::getenv("STOCKFISH_RL_FULL_REFRESH") != nullptr;
        static const bool profiling = std::getenv("STOCKFISH_RL_PROFILE") != nullptr;
        if (profiling)
        {
            static thread_local Profile profile;
            if ((profile.calls++ & 1023) == 0)
                return evaluate_position<true>(pos, useFullRefresh, &profile);
        }
        return evaluate_position<false>(pos, useFullRefresh, nullptr);
    }
};

inline Value evaluate(const Position& pos) {
    static const Model model;
    return model.evaluate(pos);
}

}

