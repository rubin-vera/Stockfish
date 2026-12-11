"""Generate a small supervised corpus with a local Stockfish UCI binary."""
import json, random, subprocess, sys
from pathlib import Path

engine = Path(sys.argv[1]).resolve()
rng = random.Random(5953)
sf = subprocess.Popen([str(engine)], cwd=engine.parent, text=True, stdin=-1, stdout=-1)
def send(cmd):
    print(cmd, file=sf.stdin, flush=True)
def until(prefix):
    while True:
        line = sf.stdout.readline()
        if not line:
            raise RuntimeError("engine stopped")
        if line.startswith(prefix):
            return line.strip()

send("setoption name MultiPV value 3")
with open(sys.argv[2], "w") as out:
    for i in range(int(sys.argv[3])):
        send("ucinewgame")
        game = []
        moves = []
        for ply in range(rng.randint(55, 125)):
            send("position startpos moves " + " ".join(moves))
            send("d")
            fen = until("Fen: ")[5:]
            send("go perft 1")
            legal = []
            while True:
                line = sf.stdout.readline()
                if not line:
                    raise RuntimeError("engine stopped")
                if line.startswith("Nodes searched:"):
                    break
                if line.strip().endswith(": 1"):
                    legal.append(line.split(":")[0])
            if len(legal) < 1:
                break
            send("go nodes 400")
            choices = {}
            while True:
                line = sf.stdout.readline()
                if not line:
                    raise RuntimeError("engine stopped")
                if line.startswith("bestmove"):
                    best = line.split()[1]
                    break
                if " multipv " in line and " pv " in line:
                    choices[int(line.split(" multipv ")[1].split()[0])] = line.split(" pv ")[1].split()[0]
            if best not in legal:
                raise RuntimeError((fen, best, legal))
            game.append([fen, legal, best])
            if rng.random() < (0.34 if ply < 10 else 0.10):
                move = rng.choice(legal)
            elif rng.random() < 0.35 and choices:
                move = rng.choice(list(choices.values()))
            else:
                move = best
            moves.append(move)
        print(json.dumps(game), file=out, flush=True)
send("quit")
sf.wait()
