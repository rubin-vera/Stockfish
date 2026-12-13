"""Independent speed trials. Linux, initialized speed-lab checkout.
python3 verify.py status
python3 verify.py control     # same binary in both slots
python3 verify.py confirm 3   # one prespecified 200-pair test, can promote
python3 verify.py run 1 2 4   # screen then confirm each candidate
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics as stats
import subprocess as sp
import sys
import tempfile
import time

from speed import build, signature, measure
from trials import git, apply

REF = "refs/speed-lab/verified"


def parse(output, count, reverse):
    measure(output, count, 1)  # Validate complete output, ignore old decision.
    rows = re.findall(r"(?m)^[ \t]*\d+\s+(\d+)\s+(\d+)\s+[+-]?\d+[ \t]*$", output)
    return [tuple(map(int, pair[::-1] if reverse else pair)) for pair in rows]


def summarize(rows):
    if len(rows) not in (30, 200):
        raise ValueError("Wrong sample size")
    ratios = [math.log(b/a) for a, b in rows]
    blocks = [stats.mean(ratios[i:i+10]) for i in range(0, len(rows), 10)]
    pct = lambda x: 100 * math.expm1(x)
    gain = pct(stats.mean(blocks))
    median = pct(stats.median(ratios))
    result = dict(pairs=len(rows), gain_pct=gain, median_pct=median,
                  blocks_pct=list(map(pct, blocks)),
                  base_nps=stats.mean(a for a,b in rows),
                  candidate_nps=stats.mean(b for a,b in rows))
    if len(rows) == 30:
        result.update(passed=gain > .5 and median > 0)
    else:
        # One-sided t bound for 20 block means (19 df), alpha=.05/20.
        # Approximate: sustained VM interference can correlate blocks.
        lower = pct(stats.mean(blocks) - 3.174 * stats.stdev(blocks)/math.sqrt(20))
        halves = [pct(stats.mean(blocks[:10])), pct(stats.mean(blocks[10:]))]
        result.update(lower_pct=lower, order_pct=halves,
                      passed=gain > .3 and lower > 0 and min(halves) > 0 and median > 0)
    return result


def phase(tool, a, b, folder, screen=False):
    rows = []
    label = "screen" if screen else "confirm"
    for i, count in enumerate([30] if screen else [100, 100]):
        order = [b, a] if i else [a, b]
        path = folder / f"{label}-{i}.log"
        print("Logging to", path, flush=True)
        with path.open("w") as log:
            sp.run([sys.executable, "-u", tool, *order, str(count)],
                   env=dict(os.environ, LC_ALL="C"), stdout=log, stderr=sp.STDOUT,
                   check=True, timeout=3600)
        rows.extend(parse(path.read_text(), count, bool(i)))
    result = summarize(rows)
    (folder / (label+".json")).write_text(json.dumps(result, indent=2))
    print(label, f"{result['gain_pct']:+.4f}% median {result['median_pct']:+.4f}%",
          flush=True)
    if not screen:
        print("Order gains (%)", [round(x,4) for x in result["order_pct"]],
              "lower bound", f"{result['lower_pct']:+.4f}%", flush=True)
    return result["passed"]


def execute(args, lab):
    cfg = json.loads((lab/"config.json").read_text())
    tool = lab/"pyshbench"
    if git("hash-object", str(tool)) != cfg["tool"]:
        sys.exit("pyshbench changed")
    root = cfg["root"]
    if not git("for-each-ref", "--format=%(refname)", REF):
        git("update-ref", REF, root, "0"*40)
    git("merge-base", "--is-ancestor", root, REF)
    print("Verified baseline", git("rev-parse", REF), flush=True)
    print(git("log", "--oneline", root+".."+REF))
    if args.action == "status":
        return
    for number in args.numbers or [0]:
        base = git("rev-parse", REF)
        candidate = base
        title = "A/A control"
        if number:
            patch = Path(f"patches/{number:02}.patch")
            title = f"Trial {number:02} - " + patch.read_text().splitlines()[0]
            if title in git("log", "--format=%s", root+".."+base).splitlines():
                print("Already verified", title)
                continue
            tree = apply(base, patch)
            env = os.environ.copy()
            for role in ("AUTHOR", "COMMITTER"):
                env.setdefault(f"GIT_{role}_NAME", "Stockfish speed trials")
                env.setdefault(f"GIT_{role}_EMAIL", "speed-trials@localhost")
            candidate = git("commit-tree", tree, "-p", base, "-m", title, env=env)
        folder = lab/"verified"/f"{time.time_ns()}-{number:02}"
        folder.mkdir(parents=True)
        (folder/"meta.json").write_text(json.dumps(dict(base=base, candidate=candidate,
            title=title, action=args.action, config=cfg), indent=2))
        print(title, folder, flush=True)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            a = build(base, Path(tmp), cfg)
            b = build(candidate, Path(tmp), cfg) if number else a
            if not signature(a) == signature(b) == cfg["nodes"]:
                sys.exit("Signature mismatch, stopped")
            if args.action == "run" and not phase(tool, a, b, folder, True):
                print("SCREEN REJECTED", title, flush=True)
                continue
            passed = phase(tool, a, b, folder)
            if not number:
                print("A/A only. Expect gain near zero. Investigate substantial bias.")
            elif passed:
                git("update-ref", REF, candidate, base)
                print("VERIFIED", title, candidate, flush=True)
            else:
                print("CONFIRMATION REJECTED", title, flush=True)


def main():
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run","confirm","control","status"])
    parser.add_argument("numbers", type=int, nargs="*")
    args = parser.parse_args()
    if (args.action in ("run","confirm")) != bool(args.numbers):
        parser.error("Supply patch numbers only for run or confirm")
    if len(set(args.numbers)) != len(args.numbers) or any(n < 1 for n in args.numbers):
        parser.error("Use distinct positive patch numbers")
    lab = Path(git("rev-parse", "--git-common-dir")).resolve()/"speed-lab"
    with (lab/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, lab)


if __name__ == "__main__":
    main()
