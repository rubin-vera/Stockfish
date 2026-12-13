"""Prob, single-tree PUCT and vondele simpleEval with the same FP32 Tiny Gyal."""
import argparse, itertools, json, math, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from bench import Engine, here
from sf15 import book

os.environ["MERIDIAN_MODEL"] = str(here/"tiny.mrd")
names = ("Prob", "PUCT", "Simple")

class Simple(Engine):
    def __init__(self):
        self.p = subprocess.Popen([str(here/"simple_nn")], text=True, stdin=-1, stdout=-1)
        self.command("uci", "uciok")
        self.send("setoption name Hash value 16")

def player(name):
    if name == "Simple":
        return Simple()
    e = Engine()
    if not any("var PUCT" in line for line in e.uci):
        raise RuntimeError("Rebuild Meridian with PUCT")
    e.mode(name)
    return e

def verify():
    a, b = player("PUCT"), Simple()
    try:
        for moves in ["", "e2e4", "e2e4 e7e5", *book]:
            pos = "position startpos" + (" moves "+moves if moves else "")
            v = float(a.command(pos+"\npolicy","policyok")[0].split()[1])
            expected = round(400*math.atanh(max(-.99999,min(.99999,v))))*2.13
            got = int(b.command(pos+"\neval","neural")[-1].split()[1])
            if abs(expected-got)>3:
                raise RuntimeError((moves,expected,got))
        move, stats, _ = a.search("startpos","nodes 250")
        assert stats["simulations"] == 250 and stats["policy_calls"] > 0
        print("Value and PUCT checks passed",flush=True)
    finally:
        a.close()
        b.close()

def game(job):
    i,w,b = job
    dest = root/f"{i}-{w}-{b}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    players = []
    try:
        for name in (w,b):
            e = player(name)
            players.append(e)
            e.command("ucinewgame\nisready","readyok")
        referee = players[int(w=="Simple")]
        moves = book[i].split()
        times = [[],[]]
        while True:
            pos = "position startpos moves "+" ".join(moves)
            status = referee.command(pos+"\nstatus","status")[-1].split()[1]
            if status != "*":
                break
            side = len(moves)%2
            e = players[side]
            if e != referee:
                e.send(pos)
            start = time.monotonic()
            mv = e.command(f"go movetime {args.ms}","bestmove")[-1].split()[1]
            times[side].append(1000*(time.monotonic()-start))
            if mv in ("0000","(none)"):
                raise RuntimeError(pos)
            moves.append(mv)
        rec = dict(index=i, white=w, black=b, moves=moves, result=status,
                   score={"1-0":1,"0-1":0,"1/2-1/2":.5}[status], times=times)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dest)
        return rec
    finally:
        for e in players:
            e.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ms", type=int, default=100)
    parser.add_argument("--pairs", type=int, choices=range(1,51), default=16)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--out", default="arena-results")
    args = parser.parse_args()
    if args.ms < 1: parser.error("Positive movetime required")
    root = Path(args.out)/f"fp32-{args.ms}ms"
    root.mkdir(parents=True,exist_ok=True)
    verify()
    jobs = [(i,w,b) for i in range(args.pairs) for w,b in itertools.permutations(names,2)]
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(game,j) for j in jobs]):
            r = f.result()
            records.append(r)
            print(len(records),"/",len(jobs),r["white"],r["black"],r["result"],flush=True)
    for a,b in itertools.combinations(names,2):
        scores = [r["score"] if r["white"]==a else 1-r["score"] for r in records
                  if {a,b}=={r["white"],r["black"]}]
        print(f"{a} vs {b}: {scores.count(1)}W {scores.count(.5)}D {scores.count(0)}L "
              f"{sum(scores)/len(scores):.1%}")
    for name in names:
        ts = [t for r in records for j,k in enumerate(("white","black")) if r[k]==name
              for t in r["times"][j]]
        print(f"{name} mean {sum(ts)/len(ts):.2f} ms/move")
