// Convert validated TSV positions to the pinned trainer's native binpack format.
#include <iostream>
#include <sstream>
#include <string>

#include "binpack.h"

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: pack_outcomes OUTPUT.binpack\n";
        return 2;
    }

    try
    {
        binpack::CompressedTrainingDataEntryWriter writer(argv[1], std::ios::trunc);
        std::string line;
        std::size_t count = 0;
        while (std::getline(std::cin, line))
        {
            std::istringstream row(line);
            std::string fen, uci;
            int ply, result;
            if (!std::getline(row, fen, '\t') || !std::getline(row, uci, '\t')
                || !(row >> ply >> result) || ply < 0 || ply > 1023
                || result < -1 || result > 1 || (uci.size() != 4 && uci.size() != 5))
                throw std::runtime_error("invalid input on row " + std::to_string(count + 1));

            auto position = chess::Position::tryFromFen(fen);
            if (!position)
                throw std::runtime_error("invalid FEN on row " + std::to_string(count + 1));

            const auto move = chess::uci::uciToMove(*position, uci);
            if (!position->isMoveLegal(move))
                throw std::runtime_error("illegal move on row " + std::to_string(count + 1));

            writer.addTrainingDataEntry({*position, move, 0, static_cast<std::uint16_t>(ply),
                                         static_cast<std::int16_t>(result)});
            ++count;
        }

        if (count == 0)
            throw std::runtime_error("no positions to pack");
        std::cout << "Packed " << count << " positions\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
