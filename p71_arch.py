"""Standalone P71 vs pinned dev, 30 or 100 measured pairs per GCC PGO target."""
import argparse
import hashlib
import math
import random
import statistics as stats
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from batch2 import ROOT, make_candidate
from pgo64 import compile_pgo, compiler_version
from fixed import phase, topology, schedule, pair
from speed import git, signature

ARCHS = ("x86-64-avx512icl", "x86-64-avx512", "x86-64-bmi2", "x86-64-avx2")


def hundred(args, a, b, folder):
    rng = random.Random(args.seed + 1)
    plan = [(1-i%2, rng.randrange(2)) for i in range(5)] + list(schedule(100,rng))
    rows = []
    print("Depth 15, 5 warmups then 100 measured pairs", flush=True)
    with (folder/"pairs.jsonl").open("w") as log:
        for i,(swap,first) in enumerate(plan,-4):
            (na,x),(nb,y) = pair([a,b],args.cpus,swap,first,args.depth)
            if i == -4:
                expected = na
            print(json.dumps(dict(round=i,warmup=i<=0,base_cpu=args.cpus[swap],
                  first="AB"[first],nodes=[na,nb],nps=[x,y])),file=log,flush=True)
            if na != expected or nb != expected:
                raise SystemExit("Depth 15 signature mismatch")
            if i > 0:
                rows.append((x,y))
                if i%10 == 0:
                    print(f"{i}/100 pairs",flush=True)
    ratios = [math.log(y/x) for x,y in rows]
    blocks = [stats.mean(ratios[i:i+10]) for i in range(0,100,10)]
    mu = stats.mean(blocks)
    margin = 2.262157 * stats.stdev(blocks)/math.sqrt(10)
    pct = lambda x: 100*math.expm1(x)
    r = dict(pairs=len(rows),base_nps=stats.mean(x for x,y in rows),
             candidate_nps=stats.mean(y for x,y in rows),gain_pct=pct(mu),
             median_pct=pct(stats.median(ratios)),ci95_pct=[pct(mu-margin),pct(mu+margin)])
    (folder/"result.json").write_text(json.dumps(r,indent=2))
    return r


def run(lab, pairs=30):
    cfg = json.loads((lab / "config.json").read_text())
    if cfg["root"] != ROOT:
        raise SystemExit("Expected original pinned dev")
    trial = make_candidate(ROOT, Path("patches/71.patch"))
    if set(git("diff", "--name-only", ROOT, trial).splitlines()) != {"src/position.cpp", "src/nnue/nnue_accumulator.cpp"}:
        raise SystemExit("Unexpected P71 diff")
    args = SimpleNamespace(cpus=[8,12], depth=15, pairs=pairs, seed=time.time_ns())
    topology(args.cpus)
    output = lab / "p71-arch" / str(args.seed)
    output.mkdir(parents=True)
    print("Results", output, flush=True)
    (output/"meta.json").write_text(json.dumps(dict(base=ROOT, trial=trial,
        targets=ARCHS, options=vars(args), gcc=compiler_version(), jobs=cfg["jobs"]), indent=2))
    for arch in ARCHS:
        folder = output / arch
        folder.mkdir()
        print("Building both PGO engines for", arch, flush=True)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            a,b = [compile_pgo(Path(tmp), rev, dict(cfg, arch=arch)) for rev in (ROOT,trial)]
            nodes = [signature(a),signature(b)]
            print("Signatures", nodes, flush=True)
            if nodes != [cfg["nodes"]]*2:
                raise SystemExit("Signature mismatch on "+arch)
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (a,b)]
            (folder/"sha256.json").write_text(json.dumps(dict(dev=hashes[0],P71=hashes[1])))
            suffix = ""
            if pairs == 100:
                r = hundred(args,a,b,folder)
                lo,hi = r["ci95_pct"]
                suffix = f" CI95=[{lo:+.4f}%, {hi:+.4f}%]"
            else:
                phase(args,a,b,folder,screen=True)
                r = json.loads((folder/"screen.json").read_text())
            print(f"RESULT {arch} dev={r['base_nps']:.0f} P71={r['candidate_nps']:.0f} "
                  f"gain={r['gain_pct']:+.4f}% median={r['median_pct']:+.4f}%{suffix}",flush=True)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs",type=int,choices=[30,100],default=30)
    opts = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    lab = Path(git("rev-parse","--git-common-dir")).resolve()/"speed-lab"
    with (lab/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(lab,opts.pairs)
