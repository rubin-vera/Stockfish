"""Linux 16-way benchmark. Run python3 parallel.py control first.
Use run 1 2 ... for sequential patches, confirm N for confirmation only.
Separate baseline starts at the pinned dev revision. No automatic pushes.
"""
import argparse, json, math, os, random, shutil, sys, tempfile, time
import statistics as stats
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from speed import build, signature
from trials import git, apply
from fixed import pair

REF = "refs/speed-lab/parallel"


def topology(cpus):
    if len(set(cpus)) != 32 or not set(cpus) <= os.sched_getaffinity(0):
        sys.exit("Need 32 distinct allowed CPUs")
    ids = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((path/k).read_text().strip() for k in ("physical_package_id","core_id"))
        siblings = (path/"thread_siblings_list").read_text().strip()
        if key in ids or siblings in ids:
            sys.exit(f"CPU {cpu} shares a core with another selected CPU")
        ids.update((key,siblings))
    if not shutil.which("taskset"):
        sys.exit("Install util-linux for taskset")
    print("32 distinct guest cores", cpus, flush=True)


def schedule(n, rng):
    # Each group of four waves covers both assignments and launch orders
    # for every lane. Balance both factors across lanes within each wave.
    swaps = [0,1]*8
    rng.shuffle(swaps)
    for _ in range(n//4):
        orders = []
        for parity in range(2):
            bits = [0,1]*4
            rng.shuffle(bits)
            other = [0,1]*4
            rng.shuffle(other)
            orders.append([bits.pop() if s else other.pop() for s in swaps])
        for i in range(4):
            yield [(s ^ (i%2), orders[i%2][j] ^ (i//2)) for j,s in enumerate(swaps)]


def report(rows, screen):
    n = 4 if screen else 16
    if len(rows) != 16*n:
        raise ValueError("Incomplete measurement")
    ratios = [math.log(y/x) for x,y,_ in rows]
    pct = lambda v: 100*math.expm1(v)
    gain = pct(stats.mean(ratios))
    median = pct(stats.median(ratios))
    first = [pct(stats.mean(r for r,(_,_,k) in zip(ratios,rows) if k==i)) for i in (0,1)]
    result = dict(pairs=len(rows), gain_pct=gain, median_pct=median, first_pct=first,
                  base_nps=stats.mean(x for x,y,k in rows),
                  candidate_nps=stats.mean(y for x,y,k in rows))
    if screen:
        result["passed"] = gain > .5 and median > 0
    else:
        # Two consecutive waves form one core-swapped time block.
        # Approximate Student t intervals with 7 df, not 255.
        blocks = [stats.mean(ratios[i:i+32]) for i in range(0,256,32)]
        mu = stats.mean(blocks)
        se = stats.stdev(blocks)/math.sqrt(8)
        halves = [pct(stats.mean(blocks[:4])),pct(stats.mean(blocks[4:]))]
        lower = pct(mu - 4.030*se)
        result.update(half_pct=halves, lower_pct=lower,
                      ci95_pct=[pct(mu-2.365*se),pct(mu+2.365*se)],
                      passed=gain>.3 and lower>0 and median>0 and min(first+halves)>0)
    return result


def phase(args, a, b, folder, screen=False):
    label = "screen" if screen else "confirm"
    rng = random.Random(args.seed + int(screen))
    n = 4 if screen else 16
    lanes = list(zip(args.cpus[::2],args.cpus[1::2]))
    plan = list(schedule(n,rng))
    rows = []
    expected = None
    print(label, "depth", args.depth, "2 warmup waves then", n*16, "pairs", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool, (folder/(label+".jsonl")).open("w") as log:
        for wave, assignments in enumerate(plan[:2]+plan, -1):
            order = list(range(16))
            rng.shuffle(order)
            jobs = {j:pool.submit(pair,[a,b],lanes[j],*assignments[j],args.depth) for j in order}
            for j in range(16):
                (na,x),(nb,y) = jobs[j].result()
                swap,first = assignments[j]
                expected = expected or na
                print(json.dumps(dict(wave=wave,warmup=wave<=0,lane=j,base_cpu=lanes[j][swap],
                      test_cpu=lanes[j][1-swap],first="AB"[first],nodes=[na,nb],nps=[x,y])),
                      file=log,flush=True)
                if na!=expected or nb!=expected:
                    sys.exit("Depth-specific bench signature changed")
                if wave>0:
                    rows.append((x,y,first))
            print(f"{len(rows)}/{n*16} measured pairs",flush=True)
    result = report(rows,screen)
    if a==b:
        result.pop("passed")
    (folder/(label+".json")).write_text(json.dumps(result,indent=2))
    for k,v in result.items():
        print(k,v,flush=True)
    return result.get("passed",False)


def execute(args, lab, cache):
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
        folder = lab/"parallel"/f"{time.time_ns()}-{number:02}"
        folder.mkdir(parents=True)
        (folder/"meta.json").write_text(json.dumps(dict(base=base, candidate=candidate,
            title=title, options=vars(args), config=cfg), indent=2))
        print(title, folder, flush=True)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            a = cache / base
            if not a.exists():
                build(base, cache, cfg)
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
                shutil.copy2(b, cache / candidate)
                git("update-ref", REF, candidate, base)
                a.unlink()
                print("VERIFIED", title, candidate, flush=True)
            else:
                print("CONFIRMATION REJECTED", title, flush=True)


def main():
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run","confirm","control","status"])
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--cpus", type=int, nargs=32, default=list(range(32)))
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
        with tempfile.TemporaryDirectory(dir=lab) as cache:
            execute(args, lab, Path(cache))


if __name__ == "__main__":
    main()
