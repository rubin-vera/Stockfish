"""Linux fixed-core trials. Start with python3 fixed.py control.
Use run 1 2 ... for screening and confirmation, or confirm 3 for confirmation only.
"""
import argparse, json, math, os, random, re, shutil, sys, tempfile, time
import statistics as stats
import subprocess as sp
from pathlib import Path
from speed import build, signature
from trials import git, apply
from verify import summarize

REF = "refs/speed-lab/fixed"


def topology(cpus):
    if len(set(cpus)) != 2 or not set(cpus) <= os.sched_getaffinity(0):
        sys.exit("Select two distinct allowed CPUs")
    ids = []
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        ids.append(tuple((path/k).read_text().strip() for k in
                         ("physical_package_id", "core_id", "thread_siblings_list")))
        print("CPU", cpu, "package/core/siblings", ids[-1])
    if ids[0][:2] == ids[1][:2] or ids[0][2] == ids[1][2]:
        sys.exit("CPUs share a core")
    if not shutil.which("taskset"):
        sys.exit("Install util-linux for taskset")


def schedule(n, rng):
    # Each consecutive pair of rounds swaps cores. In every 20 rounds
    # each engine starts first five times on each CPU.
    for start in range(0, n, 20):
        size = min(20, n-start)
        first = [i % 2 for i in range(size//2)]
        second = [1-i for i in first]
        rng.shuffle(first)
        rng.shuffle(second)
        for x, y in zip(first, second):
            yield 0, x
            yield 1, y


def parse(data):
    def field(label):
        values = re.findall(label + rb"\s*:\s*(\d+)", data)
        if len(values) != 1 or int(values[0]) <= 0:
            raise ValueError(f"Invalid bench output: {data[-300:]!r}")
        return int(values[0])
    return field(b"Nodes searched"), field(b"Nodes/second")


def pair(exes, cpus, swap, first, depth):
    procs = {}
    with tempfile.TemporaryFile() as left, tempfile.TemporaryFile() as right:
        files = [left, right]
        try:
            for k in (first, 1-first):
                procs[k] = sp.Popen(["taskset", "-c", str(cpus[k ^ swap]), exes[k],
                                     "bench", "16", "1", str(depth), "default", "depth"],
                                    stdout=sp.DEVNULL, stderr=files[k])
            for proc in procs.values():
                if proc.wait(timeout=300):
                    raise RuntimeError(f"Engine failed: {proc.args}")
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        for f in files:
            f.seek(0)
        return [parse(f.read()) for f in files]


def report(rows, starts):
    result = summarize(rows)
    ratios = [math.log(b/a) for a,b in rows]
    gain = lambda x: 100*math.expm1(stats.mean(x))
    result["first_pct"] = [gain([x for x,k in zip(ratios, starts) if k == j]) for j in (0,1)]
    result["cpu_pct"] = [gain(ratios[j::2]) for j in (0,1)]
    if len(rows) == 200:
        result["half_pct"] = result.pop("order_pct")
        blocks = [stats.mean(ratios[i:i+10]) for i in range(0,200,10)]
        margin = 2.093 * stats.stdev(blocks)/math.sqrt(20)
        result["ci95_pct"] = [100*math.expm1(stats.mean(blocks)+s*margin) for s in (-1,1)]
        result["passed"] &= min(result["first_pct"]) > 0
    return result


def phase(args, a, b, folder, screen=False):
    label = "screen" if screen else "confirm"
    n = 30 if screen else 200
    rng = random.Random(args.seed + int(screen))
    rows, starts = [], []
    expected = None
    print(label, "depth", args.depth, "5 warmups then", n, "pairs", flush=True)
    with (folder/(label+".jsonl")).open("w") as log:
        plan = [(1-i%2, rng.randrange(2)) for i in range(5)] + list(schedule(n,rng))
        for i,(swap,first) in enumerate(plan, -4):
            (na,x),(nb,y) = pair([a,b], args.cpus, swap, first, args.depth)
            expected = expected or na
            print(json.dumps(dict(round=i, warmup=i<=0, base_cpu=args.cpus[swap],
                  first="AB"[first], nodes=[na,nb], nps=[x,y])), file=log, flush=True)
            if na != expected or nb != expected:
                sys.exit("Depth-specific bench signature changed")
            if i > 0:
                rows.append((x,y))
                starts.append(first)
                if i % 10 == 0:
                    print(f"{i}/{n} pairs", flush=True)
    result = report(rows, starts)
    if a == b:
        result.pop("passed")
    (folder/(label+".json")).write_text(json.dumps(result, indent=2))
    for k,v in result.items():
        if k != "blocks_pct":
            print(k, v, flush=True)
    return result.get("passed", False)


def execute(args, lab):
    cfg = json.loads((lab/"config.json").read_text())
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
        folder = lab/"fixed"/f"{time.time_ns()}-{number:02}"
        folder.mkdir(parents=True)
        (folder/"meta.json").write_text(json.dumps(dict(base=base, candidate=candidate,
            title=title, options=vars(args), config=cfg), indent=2))
        print(title, folder, flush=True)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            a = build(base, Path(tmp), cfg)
            b = build(candidate, Path(tmp), cfg) if number else a
            if not signature(a) == signature(b) == cfg["nodes"]:
                sys.exit("Signature mismatch, stopped")
            if args.action == "run" and not phase(args, a, b, folder, True):
                print("SCREEN REJECTED", title, flush=True)
                continue
            passed = phase(args, a, b, folder)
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
    parser.add_argument("--cpus", type=int, nargs=2, default=[8,12])
    parser.add_argument("--depth", type=int, choices=[13,14,15], default=15)
    parser.add_argument("--seed", type=int, default=time.time_ns())
    args = parser.parse_args()
    if args.action != "status":
        topology(args.cpus)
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
