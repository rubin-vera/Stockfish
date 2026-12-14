"""Standalone P71 vs pinned dev, 30 measured pairs per GCC PGO target."""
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

ARCHS = ("x86-64-avx512icl", "x86-64-avx512", "x86-64-bmi2", "x86-64-avx2")


def run(lab):
    cfg = json.loads((lab / "config.json").read_text())
    if cfg["root"] != ROOT:
        raise SystemExit("Expected original pinned dev")
    trial = make_candidate(ROOT, Path("patches/71.patch"))
    if set(git("diff", "--name-only", ROOT, trial).splitlines()) != {"src/position.cpp", "src/nnue/nnue_accumulator.cpp"}:
        raise SystemExit("Unexpected P71 diff")
    args = SimpleNamespace(cpus=[8,12], depth=15, seed=time.time_ns())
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
            phase(args,a,b,folder,screen=True)
            r = json.loads((folder/"screen.json").read_text())
            print(f"RESULT {arch} dev={r['base_nps']:.0f} P71={r['candidate_nps']:.0f} "
                  f"gain={r['gain_pct']:+.4f}% median={r['median_pct']:+.4f}%",flush=True)


if __name__ == "__main__":
    import fcntl
    os.chdir(Path(__file__).resolve().parent)
    lab = Path(git("rev-parse","--git-common-dir")).resolve()/"speed-lab"
    with (lab/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(lab)
