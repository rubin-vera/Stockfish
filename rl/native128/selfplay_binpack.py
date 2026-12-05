"""Sample completed self-play games and write outcome-only native NNUE binpacks."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import chess


def records(rounds):
    for directory in rounds:
        shards = sorted(directory.glob("selfplay/worker-*.jsonl"))
        if not shards:
            raise ValueError(f"No self-play shards in {directory}")
        for shard in shards:
            with shard.open(encoding="utf-8") as src:
                for line in src:
                    if not line.endswith("\n"):
                        break
                    game = json.loads(line)
                    if game["result"] in {"1-0", "0-1", "1/2-1/2"} and game["moves"]:
                        yield game


def positions(games):
    for game in games:
        board = chess.Board(game.get("fen", chess.STARTING_FEN))
        for move in game["prefix"]:
            board.push_uci(move)
        result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[game["result"]]
        for index, uci in enumerate(game["moves"]):
            if index % 3 == 0 and not board.is_check():
                target = result if board.turn == chess.WHITE else -result
                ply = 2 * (board.fullmove_number - 1) + int(board.turn == chess.BLACK)
                yield f"{board.fen()}\t{uci}\t{ply}\t{target}\n"
            board.push_uci(uci)


def write_binpack(packer, output, games, limit, allow_short=False):
    temp = output.with_suffix(".binpack.tmp")
    count = 0
    try:
        with subprocess.Popen([packer, temp], stdin=subprocess.PIPE, text=True) as process:
            for row in positions(games):
                process.stdin.write(row)
                count += 1
                if limit and count == limit:
                    break
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Native binpack writer failed")
        if not temp.is_file() or temp.stat().st_size == 0:
            raise ValueError(f"No data written for {output.name}")
        if limit and not allow_short and count != limit:
            raise ValueError(f"Need {limit} positions for {output.name}, produced {count}")
        temp.replace(output)
        return count
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=32_768,
                        help="Maximum training positions. Use 0 to pack all eligible positions.")
    parser.add_argument("--validation-positions", type=int, default=1_024)
    parser.add_argument("--allow-short-train", action="store_true",
                        help="Write all available training positions if fewer than the cap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("rounds", nargs="+", type=Path)
    args = parser.parse_args()
    if args.positions < 0 or args.validation_positions < 1:
        parser.error("Training positions must be nonnegative and validation positions positive")
    rounds = list(dict.fromkeys(path.resolve(strict=True) for path in args.rounds))
    games = list(records(rounds))
    random.Random(args.seed).shuffle(games)
    split = max(1, len(games) // 8)
    args.output.mkdir(parents=True, exist_ok=True)
    write_binpack(args.packer, args.output / "validation.binpack", games[:split],
                  args.validation_positions)
    count = write_binpack(args.packer, args.output / "train.binpack", games[split:],
                          args.positions, allow_short=args.allow_short_train)
    if args.allow_short_train or not args.positions:
        print(count)


if __name__ == "__main__":
    main()
