"""Standalone pinned dev vs trial 64, both using GCC PGO."""
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time
from types import SimpleNamespace

from fixed import phase, topology
from speed import git, signature


def compile_pgo(folder, rev, cfg):
    tree = folder / "tree"
    git("worktree", "add", "--detach", str(tree), rev)
    try:
        src = tree / "src"
        sp.run(["make", "-j" + str(cfg["jobs"]), "profile-build",
                "ARCH=" + cfg["arch"], "COMP=gcc"], cwd=src, check=True)
        return (src / "stockfish").rename(folder / rev)
    finally:
        git("worktree", "remove", "--force", str(tree))


def main():
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    lab = Path(git("rev-parse", "--git-common-dir")).resolve() / "speed-lab"
    with (lab / "lock").open("a") as lock, tempfile.TemporaryDirectory(dir=lab) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads((lab / "config.json").read_text())
        dev = cfg["root"]
        trial = "35a8db5897d12d60bab2dc0723385c4875557dce"
        if git("rev-parse", trial+"^") != dev or git("diff", "--name-only", dev, trial) != "src/Makefile":
            raise SystemExit("Expected trial 64 directly on pinned dev")
        args = SimpleNamespace(cpus=[8,12], depth=15, seed=time.time_ns())
        topology(args.cpus)
        output = lab / "pgo64" / str(args.seed)
        output.mkdir(parents=True)
        print("Results", output, flush=True)
        (output / "meta.json").write_text(json.dumps(dict(base=dev, trial=trial,
            cfg=cfg, options=vars(args), gcc=compiler_version()), indent=2))
        print(git("diff", dev, trial), flush=True)
        a, b = [compile_pgo(Path(tmp), rev, cfg) for rev in (dev, trial)]
        nodes = [signature(a), signature(b)]
        print("PGO signatures", nodes, flush=True)
        if nodes != [cfg["nodes"]]*2:
            raise SystemExit("Bench mismatch")
        phase(args, a, b, output)


def compiler_version():
    return sp.check_output(["g++", "--version"], text=True).splitlines()[0]


if __name__ == "__main__":
    main()
