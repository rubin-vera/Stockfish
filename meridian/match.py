"""A short paired smoke match. For serious ratings use a tournament runner and a larger book."""
from bench import Engine
from collections import Counter
import sys, json

openings = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "c2c4 e7e5 b1c3 g8f6",
    "g1f3 d7d5 g2g3 c7c5",
    "e2e4 e7e6 d2d4 d7d5 b1c3",
    "e2e4 c7c6 d2d4 d7d5 e4e5",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",
    "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6",
]
def game(players,opening,limit):
    for e in players:
        e.command("ucinewgame\nisready","readyok")
    moves=opening.split()
    for turn in range(241):
        e=players[len(moves)%2]
        status=e.command("position startpos moves "+" ".join(moves)+"\nstatus","status")[-1].split()[1]
        if status!="*": return status,moves,False
        if turn==240: return "1/2-1/2",moves,True
        mv=e.command("go "+limit,"bestmove")[-1].split()[1]
        assert mv!="0000"
        moves.append(mv)

if __name__=="__main__":
    if len(sys.argv)<3: sys.exit("Usage: match.py AB Prob [evals 25000]")
    one,two=sys.argv[1:3]
    assert one!=two and {one,two} <= {"AB","Prob","Hybrid"}
    limit=" ".join(sys.argv[3:]) or "evals 25000"
    a,b=Engine(),Engine()
    counts=Counter()
    pairs=[0]*5
    try:
        a.mode(one)
        b.mode(two)
        for i,opening in enumerate(openings):
            score=0
            for side in (0,1):
                result,moves,capped=game([a,b] if not side else [b,a],opening,limit)
                pts={"1-0":2,"1/2-1/2":1,"0-1":0}[result]
                if side: pts=2-pts
                score+=pts
                counts["LDW"[pts]]+=1
                print(json.dumps(dict(pair=i+1,white=[one,two][side],black=[two,one][side],result=result,capped=capped,
                                      limit=limit,moves=" ".join(moves))),flush=True)
            pairs[score]+=1
            print("pairs",i+1,dict(counts),pairs,file=sys.stderr,flush=True)
    finally:
        a.close()
        b.close()
