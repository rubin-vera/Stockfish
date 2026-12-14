"""Run P73-122 against P71 with native GCC PGO and optional parallel testing."""
import parallel
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from fixed import topology, phase
from trials import git
from batch2 import ROOT, make_candidate
from speed import signature
from pgo64 import compile_pgo


def run(args, lab):
    cfg = json.loads((lab / "config.json").read_text())
    if cfg["root"] != ROOT:
        sys.exit("PGO comparison requires the original c256bd0873f1 baseline")
    cfg["arch"] = "native"
    base = make_candidate(ROOT, Path("patches/71.patch"))
    jobs = []
    for number in args.numbers:
        patch = Path(f"batch3/{number}.patch")
        jobs.append((number, patch.read_text().splitlines()[0], make_candidate(base, patch)))
    print("Independent candidates:", len(jobs), "P71:", base, flush=True)
    compiler = sp.check_output(["g++","--version"],text=True).splitlines()[0]
    tree = git("rev-parse", base+"^{tree}")
    trees = {n: git("rev-parse", rev+"^{tree}") for n, _, rev in jobs}
    if len(set(trees.values())) != len(jobs) or tree in trees.values():
        sys.exit("Duplicate or empty trial")
    if args.check:
        return
    topology(args.cpus)
    if args.parallel:
        parallel.topology(list(range(32)))
        print("16 parallel pairs, 256 measured, then 200 fixed pairs for passes", flush=True)
    if args.resume:
        done = set()
        for path in (lab/"batch3").glob("*/results.jsonl"):
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n = row["number"]
                if (row["status"] in ("CONFIRMED","CONFIRM_REJECTED")
                        and row.get("compiler") == compiler and row.get("base_tree") == tree
                        and n in trees and row.get("candidate_tree") == trees[n]):
                    done.add(n)
        print("Skipping completed trials", sorted(done))
        jobs = [j for j in jobs if j[0] not in done]
        if not jobs:
            return
    output = lab / "batch3" / str(time.time_ns())
    output.mkdir(parents=True)
    print("Results", output, flush=True)
    (output/"config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(args), target="profile-build", compiler=compiler), indent=2))
    errors = 0
    with tempfile.TemporaryDirectory(dir=lab) as cache:
        a = compile_pgo(Path(cache), base, cfg)
        if signature(a) != cfg["nodes"]:
            sys.exit("Baseline signature mismatch")
        for number, title, commit in jobs:
            folder = output / str(number)
            folder.mkdir()
            record = dict(number=number, title=title, base=base, candidate=commit,
                          parallel=args.parallel,
                          compiler=compiler, base_tree=tree, candidate_tree=trees[number])
            print(f"Trial {number} - {title}", flush=True)
            git("update-ref", f"refs/speed-trials/batch3/{output.name}/{number}", commit)
            try:
                with tempfile.TemporaryDirectory(dir=lab) as tmp:
                    b = compile_pgo(Path(tmp), commit, cfg)
                    if signature(b) != cfg["nodes"]:
                        raise ValueError("Default signature mismatch")
                    passed = True
                    if args.parallel:
                        waves = folder / "parallel"
                        waves.mkdir()
                        options = argparse.Namespace(**vars(args))
                        options.cpus = list(range(32))
                        passed = parallel.phase(options, a, b, waves)
                        record["waves"] = json.loads((waves/"confirm.json").read_text())
                    if passed:
                        passed = phase(args, a, b, folder)
                        record["confirm"] = json.loads((folder/"confirm.json").read_text())
                    status = "CONFIRMED" if passed else "CONFIRM_REJECTED"
            except (sp.SubprocessError, RuntimeError, ValueError, SystemExit) as exc:
                errors += 1
                status = "ERROR"
                record["error"] = str(exc)
                print("Candidate failed:", exc, flush=True)
            record["status"] = status
            gains = ""
            if "waves" in record:
                w = record["waves"]
                lo, hi = w["ci95_pct"]
                gains = (f"parallel={w['gain_pct']:+.4f}% "
                         f"parallelCI95=[{lo:+.4f}%, {hi:+.4f}%]")
            if "confirm" in record:
                r = record["confirm"]
                lo, hi = r["ci95_pct"]
                gains += (" " if gains else "") + (f"gain={r['gain_pct']:+.4f}% median={r['median_pct']:+.4f}% "
                         f"CI95=[{lo:+.4f}%, {hi:+.4f}%]")
            with (output/"results.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
            print(f"RESULT {number} {status} {gains} {title}", flush=True)
    if errors:
        sys.exit(f"{errors} candidate errors, see log")


def main():
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numbers", type=int, nargs="*")
    p.add_argument("--check", action="store_true")
    p.add_argument("--parallel", action="store_true",
                   help="256 pairs on CPUs 0-31, then verify passes on 8 and 12")
    p.add_argument("--resume", action="store_true", help="Skip completed trials from matching runs")
    p.add_argument("--seed", type=int, default=time.time_ns())
    args = p.parse_args()
    args.depth = 15
    args.cpus = [8, 12]
    available = range(73, 123)
    args.numbers = args.numbers or list(available)
    if len(set(args.numbers)) != len(args.numbers) or not set(args.numbers) <= set(available):
        p.error("Choose distinct existing patch numbers")
    lab = Path(git("rev-parse", "--git-common-dir")).resolve() / "speed-lab"
    with (lab/"lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another speed test is active. Stop it before starting batch 3.")
        run(args,lab)


if __name__ == "__main__":
    main()
