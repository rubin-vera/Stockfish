"""Portable UCI regression tests and cold-position benchmark, no Python packages."""
import sys, subprocess, time, statistics
from pathlib import Path

here=Path(__file__).resolve().parent
K="r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
E="8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
positions=[
    "startpos",
    "startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
    "startpos moves d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3",
    "fen "+K,"fen "+E,
    "fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 9",
    "fen 2r3k1/5pp1/4p2p/1p6/3P4/4P2P/1P3PP1/2R3K1 b - - 0 30",
    "startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3"
]
class Engine:
    def __init__(self,path=here/"meridian"):
        self.p=subprocess.Popen([str(path)],text=True,stdin=-1,stdout=-1)
        self.uci=self.command("uci","uciok")
        self.leela=any("combo default Leela" in l for l in self.uci)
    def send(self,s):
        print(s,file=self.p.stdin,flush=True)
    def command(self,s,prefix):
        if s: self.send(s)
        out=[]
        while True:
            line=self.p.stdout.readline()
            if not line or "info string error" in line: raise RuntimeError((s,line))
            out.append(line.strip())
            if line.startswith(prefix): return out
    def close(self):
        self.send("quit")
        self.p.wait(timeout=5)
        assert self.p.returncode==0
    def mode(self,m,d):
        self.send(f"setoption name Policy value {m}\nsetoption name PolicyDepth value {d}")
        self.command("isready","readyok")
    def search(self,pos,limit):
        out=self.command("ucinewgame\nposition "+pos+"\ngo "+limit,"bestmove")
        fields=out[-2].split()[2:]
        return out[-1].split()[1],dict(zip(fields[::2],map(int,fields[1::2]))),out[:-2]

def test(e):
    for pos,d,n in [("startpos",5,4865609),("fen "+K,4,4085603),("fen "+E,5,674624),
                    ("startpos moves e2e4 e7e5",2,835)]:
        assert e.command(f"position {pos}\nperft {d}","perft")[-1]==f"perft {n}"
    for m in ["Off","Light"]+(["Leela"] if e.leela else []):
        e.mode(m,6)
        for pos,expected in [
            ("startpos moves f2f3 e7e5 g2g4","d8h4"),
            ("startpos moves e2e4 e7e5 f1c4 b8c6 d1h5 g8f6","h5f7"),
            ("fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1","0000"),
            ("fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1","0000")]:
            move,stats,info=e.search(pos,"depth 4")
            assert move==expected,(m,pos,move)
            if expected!="0000": assert "mate 1" in info[-1]
            else: assert ("mate 0" if "6Q1" in pos else "cp 0") in info[-1]
        _,stats,_=e.search("startpos","nodes 10000")
        assert stats["nodes"]==10000
        assert (stats["policy_calls"]>0)==(m!="Off")
        t=time.monotonic()
        e.search("startpos","movetime 80")
        assert .045<time.monotonic()-t<1.5
        e.send("position startpos\ngo infinite")
        time.sleep(.05)
        assert e.command("stop","bestmove")[-1]!="bestmove 0000"
    print("Passed perft, terminal positions, mates, nodes, clock and stop",flush=True)

def bench(e,depth,reps):
    configs=[("Off",6),("Light",4),("Light",6)]
    if e.leela: configs += [("Leela",d) for d in [4,5,6,7,99]]
    print("Mode depth   nodes  qnodes  calls  hits  ms    NPS   bestmoves",flush=True)
    results={c:[] for c in configs}
    for rep in range(reps):
        for m,d in (configs if rep%2==0 else configs[::-1]):
            e.mode(m,d)
            e.search("startpos","depth 6")
            moves=[]; stats=[]
            for pos in positions:
                mv,a,info=e.search(pos,f"depth {depth}")
                assert int(info[-1].split()[2])==depth
                moves.append(mv)
                stats.append(a)
            s={k:sum(x[k] for x in stats) for k in stats[0]}
            results[m,d].append(s["us"])
            if rep==reps-1:
                us=statistics.median(results[m,d])
                print(m,d,s["nodes"],s["qnodes"],s["policy_calls"],s["policy_hits"],
                      round(us/1000,1),round(s["nodes"]*1e6/us),*moves,flush=True)
if __name__=="__main__":
    e=Engine()
    try:
        test(e)
        if len(sys.argv)>1: bench(e,int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 1)
    finally:
        e.close()
