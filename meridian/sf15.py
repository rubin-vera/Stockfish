"""Paired fixed-node or mixed-clock matches against Stockfish 15.0. Run from the branch root."""
import argparse
import json
import math
import subprocess
import time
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
        remaining = args.base_ms * 1_000_000
        timed_out = False
        counts = []
        while True:
            pos = "position startpos moves " + " ".join(moves)
            result = ref.command(pos + "\nstatus", "status")[-1].split()[1]
            if result != "*":
                break
            e = players[len(moves) % 2]
            if e is not ref:
                e.send(pos)
            if e is ref and args.base_ms:
                color = "b" if side else "w"
                cmd = f"go {color}time {remaining // 1_000_000} {color}inc {args.inc_ms}"
                start = time.monotonic_ns()
                lines = e.command(cmd, "bestmove")
                remaining -= time.monotonic_ns() - start
                if remaining <= 0:
                    timed_out = True
                    result = "1-0" if side else "0-1"
                    break
                remaining += args.inc_ms * 1_000_000
                counts.extend(int(x.split()[3]) for x in lines if x.startswith("info string nodes "))
                line = lines[-1]
            else:
                limit = args.meridian_nodes if e is ref else args.nodes
                line = e.command(f"go nodes {limit}", "bestmove")[-1]
            move = line.split()[1]
            if move in ("0000", "(none)"):
                raise RuntimeError((pos, line))
            moves.append(move)
        score = {"1-0": 1, "1/2-1/2": .5, "0-1": 0}[result]
        rec = dict(pair=i, white="SF15" if side else "Prob", result=result,
                   prob_limit=None if args.base_ms else args.meridian_nodes,
                   base_ms=args.base_ms, inc_ms=args.inc_ms, timeout=timed_out,
                   meridian_nodes=counts, remaining_ms=remaining // 1_000_000,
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
    parser.add_argument("--base-ms", type=int, default=0, help="Meridian only, 0 uses fixed nodes")
    parser.add_argument("--inc-ms", type=int, default=0)
    parser.add_argument("--meridian-nodes", type=int, help="Override --nodes for Prob only")
    args = parser.parse_args()
    if args.meridian_nodes is None:
        args.meridian_nodes = args.nodes
    elif args.base_ms or args.meridian_nodes <= 0:
        parser.error("--meridian-nodes requires a positive limit and no clock")
    if args.nodes <= 0 or min(args.base_ms, args.inc_ms) < 0 or (args.inc_ms and not args.base_ms):
        parser.error("Invalid node or clock settings")
    root = Path(args.out) / str(args.nodes)
    if args.base_ms:
        root = root / f"prob-{args.base_ms}+{args.inc_ms}"
    elif args.meridian_nodes != args.nodes:
        root = root / f"prob-nodes-{args.meridian_nodes}"
        print(f"Prob {args.meridian_nodes:,} vs SF15 {args.nodes:,} nodes/move", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    scores, nodes, flags = [], [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, (i, side)) for i in range(args.pairs) for side in (0, 1)]
        for future in as_completed(jobs):
            rec = future.result()
            nodes.extend(rec.get("meridian_nodes", []))
            flags += rec.get("timeout", False)
            scores.append(rec["points"])
            print(f'{len(scores)}/{len(jobs)} pair {rec["pair"]} White {rec["white"]} '
                  f'{rec["result"]} | Prob {scores.count(1)}W {scores.count(.5)}D '
                  f'{scores.count(0)}L', flush=True)
    if args.base_ms:
        print(f"Prob time losses {flags}, mean nodes/move {sum(nodes)/max(1,len(nodes)):,.0f}")
    p = sum(scores)/len(scores)
    print(f"Meridian score {p:.2%}")
    if 0 < p < 1:
        print(f"Descriptive Elo difference {400*math.log10(p/(1-p)):+.0f}")
