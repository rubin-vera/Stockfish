"""Independent two-core PGO confirmation of trial 72 (01 + 34 + 62)."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from batch2 import ROOT, make_candidate
from pgo64 import compile_pgo, compiler_version
from fixed import phase, topology
from speed import git, signature

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vs71", action="store_true", help="Use P71 as the baseline")
    opts = parser.parse_args()
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    lab = Path(git("rev-parse", "--git-common-dir")).resolve() / "speed-lab"
    with (lab / "lock").open("a") as lock, tempfile.TemporaryDirectory(dir=lab) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads((lab / "config.json").read_text())
        dev = cfg["root"]
        if dev != ROOT:
            raise SystemExit("Expected original pinned dev")
        trial = make_candidate(dev, Path("patches/72.patch"))
        files = set(git("diff", "--name-only", dev, trial).splitlines())
        if files != {"src/Makefile", "src/position.cpp", "src/nnue/nnue_accumulator.cpp"}:
            raise SystemExit("Unexpected combined diff")
        base = make_candidate(dev, Path("patches/71.patch")) if opts.vs71 else dev
        if opts.vs71 and git("diff","--name-only",base,trial) != "src/Makefile":
            raise SystemExit("Expected only the vector preference change")
        print("P72 vs", "P71" if opts.vs71 else "clean dev", flush=True)
        args = SimpleNamespace(cpus=[8,12], depth=15, seed=time.time_ns())
        topology(args.cpus)
        output = lab / "pgo72" / str(args.seed)
        output.mkdir(parents=True)
        git("update-ref", f"refs/speed-trials/pgo72/{args.seed}", trial)
        print("Results", output, flush=True)
        (output / "meta.json").write_text(json.dumps(dict(base=base, trial=trial,
            cfg=cfg, options=vars(args), gcc=compiler_version()), indent=2))
        print(git("diff", base, trial), flush=True)
        a, b = [compile_pgo(Path(tmp), rev, cfg) for rev in (base, trial)]
        nodes = [signature(a), signature(b)]
        print("PGO signatures", nodes, flush=True)
        if nodes != [cfg["nodes"]]*2:
            raise SystemExit("Bench mismatch")
        phase(args, a, b, output)


if __name__ == "__main__":
    main()
