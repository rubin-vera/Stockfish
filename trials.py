"""Run numbered speed trials sequentially, or check patch composition with --check."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def git(*args, env=None):
    return sp.check_output(["git", *args], env=env, text=True).strip()


def apply(base, patch):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("read-tree", base, env=env)
        git("apply", "--cached", "--whitespace=error", str(patch), env=env)
        return git("write-tree", env=env)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="*", type=int, choices=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base = git("rev-parse", "refs/heads/speed-baseline")
    numbers = args.numbers or list(range(1, 21))
    if len(set(numbers)) != len(numbers) or not all(1 <= n <= 20 for n in numbers):
        parser.error("Use distinct numbers from 1 through 20")
    for i in numbers:
        patch = Path(f"patches/{i:02}.patch")
        title = f"Trial {i:02} - " + patch.read_text().splitlines()[0]
        print(title, flush=True)
        if args.check:
            apply("speed-baseline", patch)
            base = apply(base, patch)
            continue
        base = git("rev-parse", "refs/heads/speed-baseline")
        if title in git("log", "-20", "--format=%s", base).splitlines():
            print("Already accepted")
            continue
        tree = apply(base, patch)
        env = os.environ.copy()
        for role in ("AUTHOR", "COMMITTER"):
            env.setdefault(f"GIT_{role}_NAME", "Stockfish speed trials")
            env.setdefault(f"GIT_{role}_EMAIL", "speed-trials@localhost")
        candidate = git("commit-tree", tree, "-p", base, "-m", title, env=env)
        git("update-ref", f"refs/speed-trials/{i:02}/{base}", candidate)
        print("Candidate", candidate, "on", base, flush=True)
        sp.run([sys.executable, "speed.py", "test", candidate], check=True)
    if args.check:
        print("Independent and cumulative application passed")


if __name__ == "__main__":
    main()
