"""Independent batch 2 trials. python3 batch2.py [21 22 ...]"""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from parallel import topology, phase
from trials import apply, git
from speed import build, signature

ROOT = "c256bd0873f1ab708fc8b88eea32d3818c431ff4"


def make_candidate(root, patch):
    title = patch.read_text().splitlines()[0]
    tree = apply(root, patch)
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env.setdefault(f"GIT_{role}_NAME", "Stockfish speed trials")
        env.setdefault(f"GIT_{role}_EMAIL", "speed-trials@localhost")
    return git("commit-tree", tree, "-p", root, "-m", f"Trial {patch.stem} - {title}", env=env)


def run(args, lab):
    cfg = json.loads((lab / "config.json").read_text())
    if cfg["root"] != ROOT:
        sys.exit("Batch 2 requires the original c256bd0873f1 baseline")
    jobs = []
    for number in args.numbers:
        patch = Path(f"patches/{number:02}.patch")
        jobs.append((number, patch.read_text().splitlines()[0], make_candidate(ROOT, patch)))
    print("Independent candidates:", len(jobs), "base:", ROOT, flush=True)
    if args.check:
        return
    topology(args.cpus)
    output = lab / "batch2" / str(time.time_ns())
    output.mkdir(parents=True)
    print("Results", output, flush=True)
    (output/"config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(args)), indent=2))
    errors = 0
    with tempfile.TemporaryDirectory(dir=lab) as cache:
        a = build(ROOT, Path(cache), cfg)
        if signature(a) != cfg["nodes"]:
            sys.exit("Baseline signature mismatch")
        for number, title, commit in jobs:
            folder = output / str(number)
            folder.mkdir()
            record = dict(number=number, title=title, base=ROOT, candidate=commit)
            print(f"Trial {number} - {title}", flush=True)
            git("update-ref", f"refs/speed-trials/batch2/{output.name}/{number}", commit)
            try:
                with tempfile.TemporaryDirectory(dir=lab) as tmp:
                    b = build(commit, Path(tmp), cfg)
                    if signature(b) != cfg["nodes"]:
                        raise ValueError("Default signature mismatch")
                    def measure(label, screen):
                        passed = phase(args, a, b, folder, screen)
                        record[label] = json.loads((folder/(label+".json")).read_text())
                        return passed
                    if not args.confirm and not measure("screen", True):
                        status = "SCREEN_REJECTED"
                    elif measure("confirm", False):
                        status = "CONFIRMED"
                    else:
                        status = "CONFIRM_REJECTED"
            except (sp.SubprocessError, RuntimeError, ValueError, SystemExit) as exc:
                errors += 1
                status = "ERROR"
                record["error"] = str(exc)
                print("Candidate failed:", exc, flush=True)
            record["status"] = status
            gains = " ".join(f"{k}={record[k]['gain_pct']:+.4f}%" for k in ("screen","confirm") if k in record)
            print(f"RESULT {number} {status} {gains} {title}", flush=True)
            with (output/"results.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
    if errors:
        sys.exit(f"{errors} candidate errors, see log")


def main():
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numbers", type=int, nargs="*")
    p.add_argument("--check", action="store_true")
    p.add_argument("--confirm", action="store_true", help="Skip screening and run 256 pairs")
    p.add_argument("--seed", type=int, default=time.time_ns())
    args = p.parse_args()
    args.depth = 15
    args.cpus = list(range(32))
    args.numbers = args.numbers or list(range(21,71))
    if len(set(args.numbers)) != len(args.numbers) or not all(21<=i<=70 for i in args.numbers):
        p.error("Choose distinct patch numbers 21 through 70")
    lab = Path(git("rev-parse", "--git-common-dir")).resolve() / "speed-lab"
    with (lab/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args,lab)


if __name__ == "__main__":
    main()
