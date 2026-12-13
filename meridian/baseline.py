"""FP32 simpleEval benchmark and paired SF15 match."""
import argparse, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from arena import Simple, verify
from bench import Engine, positions
from sf15 import Stockfish, book


def search(e, pos, limit):
    e.send("position "+pos)
    start = time.perf_counter()
    lines = e.command(f"go nodes {limit}", "bestmove")
    elapsed = time.perf_counter()-start
    move = lines[-1].split()[1]
    if move in ("0000", "(none)"):
        raise RuntimeError((pos, lines[-3:]))
    if isinstance(e, Simple):
        stats = next((x for x in lines if x.startswith("info string simple nodes ")), None)
        if not stats:
            raise RuntimeError("Rebuild simple_nn with build_simple.py")
        fields = stats.split()
        return move, int(fields[4]), int(fields[6]), elapsed
    return move, None, None, elapsed


def benchmark(limit):
    verify()
    e = Simple()
    total = calls = seconds = 0
    try:
        for i, pos in enumerate(positions, 1):
            e.command("ucinewgame\nisready","readyok")
            mv, n, q, t = search(e,pos,limit)
            if not (n and q):
                raise RuntimeError((pos,n,q))
            total += n
            calls += q
            seconds += t
            print(f"{i} {mv} {n:,} nodes {q:,} NN calls {n/t:,.0f} NPS",flush=True)
    finally:
        e.close()
    print(f"Simple FP32: {total/seconds:,.0f} NPS, {calls/seconds:,.0f} NN evals/s, "
          f"{calls/total:.2%} calls/node",flush=True)


def game(i, side):
    dest = root/f"{i:02d}-{side}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    ref = Engine()
    players = []
    try:
        players.append(Simple())
        players.append(Stockfish(args.sf.resolve()))
        for e in players:
            e.command("ucinewgame\nisready","readyok")
        moves = book[i].split()
        counts = []
        while True:
            pos = "startpos moves "+" ".join(moves)
            result = ref.command("position "+pos+"\nstatus","status")[-1].split()[1]
            if result != "*":
                break
            who = (len(moves)%2)^side
            move,n,q,t = search(players[who],pos,args.nodes)
            if not who:
                counts.append([n,q,t])
            moves.append(move)
        pts = {"1-0":1,"0-1":0,"1/2-1/2":.5}[result]
        rec = dict(pair=i,white="SF15" if side else "Simple",result=result,
                   points=1-pts if side else pts, moves=moves, simple_stats=counts)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dest)
        return rec
    finally:
        ref.close()
        for e in players:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf",type=Path)
    parser.add_argument("--nodes",type=int,default=100000)
    parser.add_argument("--pairs",type=int,choices=range(1,51),default=16)
    parser.add_argument("--workers",type=int,default=32)
    parser.add_argument("--out",type=Path,default=Path("simple-fp32-vs-sf15"))
    args = parser.parse_args()
    if args.nodes < 1: parser.error("positive --nodes required")
    benchmark(args.nodes)
    if args.sf:
        root = args.out/str(args.nodes)
        root.mkdir(parents=True,exist_ok=True)
        scores = []
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(game,i,c) for i in range(args.pairs) for c in (0,1)]
            for job in as_completed(jobs):
                r = job.result()
                scores.append(r["points"])
                print(f'{len(scores)}/{len(jobs)} pair {r["pair"]} White {r["white"]} '
                      f'{r["result"]} | Simple {scores.count(1)}W {scores.count(.5)}D '
                      f'{scores.count(0)}L',flush=True)
        print(f"Simple FP32 score {sum(scores)/len(scores):.2%}")
