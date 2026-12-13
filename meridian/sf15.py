"""Paired fixed-node matches against Stockfish 15.0. Run from the branch root."""
import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from bench import Engine
from scaling import book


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
