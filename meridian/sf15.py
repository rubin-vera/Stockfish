"""Paired fixed-node matches against Stockfish 15.0. Run from the branch root."""
import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from bench import Engine

# UCI opening moves, in the same order as the original scaling suite.
book = """e2e4 e7e5 g1f3 b8c6 f1b5 a7a6
d2d4 d7d5 c2c4 e7e6 b1c3 g8f6
e2e4 c7c5 g1f3 d7d6 d2d4 c5d4
d2d4 g8f6 c2c4 e7e6 b1c3 f8b4
c2c4 e7e5 b1c3 g8f6
g1f3 d7d5 g2g3 c7c5
e2e4 e7e6 d2d4 d7d5 b1c3
e2e4 c7c6 d2d4 d7d5 e4e5
d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6
e2e4 e7e5 g1f3 g8f6 f3e5 d7d6
d2d4 d7d5 c2c4 c7c6 g1f3 g8f6
e2e4 c7c5 b1c3 b8c6 g2g3 g7g6
e2e4 e7e5 g1f3 b8c6 f1c4 f8c5
e2e4 e7e5 g1f3 b8c6 d2d4 e5d4
e2e4 e7e5 g1f3 b8c6 f1b5 g8f6
e2e4 e7e5 b1c3 g8f6 f2f4 d7d5
e2e4 e7e5 f2f4 e5f4 g1f3
e2e4 c7c5 g1f3 b8c6 f1b5 g7g6
e2e4 c7c5 c2c3 g8f6 e4e5 f6d5
e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6
e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6
e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5
e2e4 e7e6 d2d4 d7d5 e4e5 c7c5
e2e4 e7e6 d2d4 d7d5 b1d2 c7c5
e2e4 e7e6 d2d4 d7d5 e4d5 e6d5
e2e4 c7c6 d2d4 d7d5 b1c3 d5e4
e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 c2c4
e2e4 d7d5 e4d5 d8d5 b1c3 d5a5
e2e4 d7d6 d2d4 g8f6 b1c3 g7g6
e2e4 g8f6 e4e5 f6d5 d2d4 d7d6
d2d4 d7d5 c2c4 d5c4 g1f3 g8f6
d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5
d2d4 d7d5 g1f3 g8f6 c1f4 c7c5
d2d4 g8f6 c2c4 e7e6 g1f3 b7b6
d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3
d2d4 g8f6 c2c4 g7g6 b1c3 d7d5
d2d4 g8f6 c2c4 c7c5 d4d5 e7e6
d2d4 g8f6 c2c4 c7c5 d4d5 b7b5
d2d4 f7f5 g2g3 g8f6 f1g2 g7g6
d2d4 g8f6 c1g5 e7e6 e2e4 h7h6
d2d4 d7d5 c2c4 c7c6 b1c3 g8f6 g1f3 e7e6
c2c4 c7c5 g1f3 g8f6 b1c3 b8c6
c2c4 g8f6 b1c3 e7e6 e2e4
c2c4 e7e5 g2g3 b8c6 f1g2 g7g6
g1f3 g8f6 c2c4 g7g6 b1c3 f8g7
g1f3 d7d5 c2c4 d5d4
g2g3 d7d5 f1g2 e7e5 d2d3
b2b3 e7e5 c1b2 b8c6 e2e3
f2f4 d7d5 g1f3 g8f6 e2e3
e2e4 g7g6 d2d4 f8g7 b1c3 d7d6""".splitlines()


class Stockfish(Engine):
    def __init__(self, path):
        self.p = subprocess.Popen([str(path)], text=True, stdin=-1, stdout=-1)
        ids = self.command("uci", "uciok")
        if not any(line.split()[:4] == ["id", "name", "Stockfish", "15"] for line in ids):
            self.close()
            raise ValueError([line for line in ids if line.startswith("id name")])
        self.send("setoption name Threads value 1\nsetoption name Hash value 16")


def play(job):
    i, side = job
    dest = root / f"{i:02d}-{side}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    players = []
    try:
        ref = Engine()
        players.append(ref)
        ref.mode("Prob")
        players.append(Stockfish(args.sf.resolve()))
        if side:
            players.reverse()
        for e in players:
            e.command("ucinewgame\nisready", "readyok")
        moves = book[i].split()
        while True:
            pos = "position startpos moves " + " ".join(moves)
            result = ref.command(pos + "\nstatus", "status")[-1].split()[1]
            if result != "*":
                break
            e = players[len(moves) % 2]
            if e is not ref:
                e.send(pos)
            line = e.command(f"go nodes {args.nodes}", "bestmove")[-1]
            move = line.split()[1]
            if move in ("0000", "(none)"):
                raise RuntimeError((pos, line))
            moves.append(move)
        score = {"1-0": 1, "1/2-1/2": .5, "0-1": 0}[result]
        rec = dict(pair=i, white="SF15" if side else "Prob", result=result,
                   points=1-score if side else score, nodes=args.nodes, moves=moves)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dest)
        return rec
    finally:
        for e in players:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sf", type=Path)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--pairs", type=int, choices=range(1, len(book)+1), default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", default="sf15-results")
    args = parser.parse_args()
    root = Path(args.out) / str(args.nodes)
    root.mkdir(parents=True, exist_ok=True)
    scores = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, (i, side)) for i in range(args.pairs) for side in (0, 1)]
        for future in as_completed(jobs):
            rec = future.result()
            scores.append(rec["points"])
            print(f'{len(scores)}/{len(jobs)} pair {rec["pair"]} White {rec["white"]} '
                  f'{rec["result"]} | Prob {scores.count(1)}W {scores.count(.5)}D '
                  f'{scores.count(0)}L', flush=True)
    p = sum(scores)/len(scores)
    print(f"Meridian score {p:.2%}")
    if 0 < p < 1:
        print(f"Descriptive Elo difference {400*math.log10(p/(1-p)):+.0f}")
