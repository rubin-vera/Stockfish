"""Linux VM: run from the repository root. See SPEED.md."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time


def git(*args):
    return sp.check_output(["git", *args], text=True).strip()


def measure(output, runs, stage):
    rows = [tuple(map(int, m)) for m in re.findall(
        r"(?m)^[ \t]*(\d+)\s+(\d+)\s+(\d+)\s+([+-]?\d+)[ \t]*$", output)]
    if len(rows) != runs or "P(speedup > 0)" not in output:
        raise ValueError("Incomplete pyshbench output")
    for i, (index, a, b, delta) in enumerate(rows, 1):
        if index != i or min(a, b) <= 0 or b-a != delta:
            raise ValueError("Invalid benchmark row")
    base = sum(r[1] for r in rows)
    gain = sum(r[3] for r in rows)
    # Compare exact NPS totals before rounding. First gate is strict.
    passed = gain*200 > base if stage == 1 else gain*200 >= stage*base
    return dict(base_nps=base/runs, test_nps=(base+gain)/runs,
                gain_pct=100*gain/base, gate_pct=stage/2, passed=passed)


def build(sha, directory, cfg):
    tree = directory / "tree"
    git("worktree", "add", "--detach", str(tree), sha)
    try:
        src = tree / "src"
        sp.run(["make", "-j"+str(cfg["jobs"]), "build", "ARCH="+cfg["arch"],
                "COMP=gcc"], cwd=src, check=True)
        exe = directory / sha
        (src / "stockfish").rename(exe)
        return exe
    finally:
        git("worktree", "remove", "--force", str(tree))


def signature(exe):
    result = sp.run([exe, "bench"], capture_output=True, text=True,
                    check=True, timeout=300)
    nodes = re.findall(r"Nodes searched\s*:\s*(\d+)", result.stderr)
    if len(nodes) != 1 or int(nodes[0]) <= 0:
        sys.exit("Missing bench signature")
    return int(nodes[0])


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("--arch", default="native")
    init.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    init.add_argument("--runs", type=int, default=30)
    sub.add_parser("status")
    sub.add_parser("test").add_argument("commit")
    args = p.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel"))
    lab = Path(git("rev-parse", "--git-common-dir")).resolve() / "speed-lab"
    lab.mkdir(exist_ok=True)
    with (lab / "lock").open("a") as lock:
        execute(args, lab, lock, fcntl)


def execute(args, lab, lock, fcntl):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Another test is active")
    config = lab / "config.json"
    ref = "refs/heads/speed-baseline"
    tool = lab / "pyshbench"
    if args.action == "init":
        if config.exists() or git("branch", "--list", "speed-baseline"):
            sys.exit("Baseline already exists")
        if args.jobs < 1 or args.runs < 2 or args.runs % 2:
            sys.exit("Use positive jobs and an even run count >= 2")
        import psutil
        if (psutil.cpu_count(logical=False) or 0) < 2:
            sys.exit("pyshbench needs at least two visible physical cores")
        git("fetch", "https://github.com/official-stockfish/Stockfish.git", "master")
        root = git("rev-parse", "FETCH_HEAD")
        git("fetch", "https://github.com/hazzl/pyshbench.git", "master")
        blob = git("rev-parse", "FETCH_HEAD:pyshbench")
        if blob != "355f42158aee2f36851a49d649643c3c57f5032d":
            sys.exit("Unexpected pyshbench version. Review before running.")
        tool.write_bytes(sp.check_output(["git", "cat-file", "blob", blob]))
        cfg = dict(root=root, arch=args.arch, jobs=args.jobs, runs=args.runs, tool=blob)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            cfg["nodes"] = signature(build(root, Path(tmp), cfg))
        git("branch", "speed-baseline", root)
        config.write_text(json.dumps(cfg, indent=2))
    if not config.exists():
        sys.exit("Run init first")
    cfg = json.loads(config.read_text())
    base = git("rev-parse", ref)
    git("merge-base", "--is-ancestor", cfg["root"], base)
    stage = 1 + int(git("rev-list", "--count", cfg["root"]+".."+base))
    print(cfg, "\nBaseline", base, "\nNext gate", ">" if stage == 1 else ">=",
          f"{stage/2:.1f}%", "\nLogs", lab, flush=True)
    if args.action != "test":
        return
    test = git("rev-parse", "--verify", "--end-of-options", args.commit+"^{commit}")
    if git("show", "-s", "--format=%P", test) != base:
        sys.exit("Expected one commit directly on speed-baseline")
    if git("hash-object", str(tool)) != cfg["tool"]:
        sys.exit("pyshbench changed")
    run = lab / (str(time.time_ns())+"-"+test[:10])
    run.mkdir()
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        a, b = [build(x, Path(tmp), cfg) for x in (base, test)]
        if not signature(a) == signature(b) == cfg["nodes"]:
            sys.exit("Bench signature changed. Baseline unchanged.")
        print("Benchmark log", run / "bench.log", flush=True)
        with (run / "bench.log").open("w") as log:
            sp.run([sys.executable, "-u", tool, a, b, str(cfg["runs"])],
                   stdout=log, stderr=sp.STDOUT, check=True, timeout=3600,
                   env=dict(os.environ, LC_ALL="C"))
    output = (run / "bench.log").read_text()
    print(output)
    result = measure(output, cfg["runs"], stage)
    result.update(base=base, candidate=test, config=cfg)
    (run / "result.json").write_text(json.dumps(result, indent=2))
    if result["passed"]:
        if "branch "+ref in git("worktree", "list", "--porcelain").splitlines():
            sys.exit("Switch off speed-baseline before promoting")
        git("update-ref", "-m", "speed-lab promotion", ref, test, base)
    print("KEPT" if result["passed"] else "REJECTED", f"{result['gain_pct']:+.5f}%")


if __name__ == "__main__":
    main()
