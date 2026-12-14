"""Local 5+0.05 Stockfish SPRT. Run from the speed-lab checkout on Linux."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess as sp
import tempfile
import zipfile

BASE = "84eda064146c63fa3b75464ad423d6bffce4d659"
PATCH = "5d7a26ad9844d1640a481f7824b815a7ff5c7ba6"
FC = "7fe3497eac7cbd71cba50452945d4c405bb52f5d"
BOOK_REV = "37751b08db745aa02babfa74056dd1168b9da803"
BOOK = "UHO_Lichess_4852_v1.epd"
REPO = Path(__file__).resolve().parent
RUN = REPO / "sprt-64-5s-50ms"
BRANCH = "disable-gcc-loop-unrolling"


def git(*args):
    return sp.check_output(["git","-C",REPO,*args],text=True).strip()


def download(url, dest):
    sp.run(["curl","-fL","--retry","4","-o",dest,url],check=True)


def prepare(jobs):
    with tempfile.TemporaryDirectory(dir=RUN) as temp:
        tmp = Path(temp)
        if not Path(BOOK).is_file():
            archive = tmp/"book.zip"
            download(f"https://raw.githubusercontent.com/official-stockfish/books/{BOOK_REV}/{BOOK}.zip",archive)
            with zipfile.ZipFile(archive) as z:
                with z.open(BOOK) as src, (tmp/BOOK).open("wb") as out:
                    shutil.copyfileobj(src,out)
            (tmp/BOOK).rename(BOOK)
        if not Path("fastchess").is_file():
            archive = tmp/"fc.zip"
            download(f"https://codeload.github.com/Disservin/fastchess/zip/{FC}",archive)
            sp.run(["unzip","-q",archive,"-d",tmp],check=True)
            src = next(tmp.glob("*/Makefile")).parent
            sp.run(["make",f"-j{jobs}","CXX=g++",f"GIT_SHA={FC[:8]}","GIT_DATE=01010101"],
                   cwd=src,check=True)
            (src/"fastchess").rename("fastchess")
        sp.run(["./fastchess","--version"],check=True)
        if any(not Path(name).exists() for name in ("patch64","master")):
            git("fetch","--no-tags","origin","master",BRANCH)
            if git("rev-parse",PATCH+"^") != BASE or git("diff","--name-only",BASE,PATCH)!="src/Makefile":
                raise SystemExit("Unexpected branch diff")
        counts = []
        for name,rev in (("patch64",PATCH),("master",BASE)):
            if not Path(name).exists():
                tree = tmp/"tree"
                git("worktree","add","--detach",tree,rev)
                try:
                    sp.run(["make",f"-j{jobs}","profile-build","ARCH=native","COMP=gcc"],
                           cwd=tree/"src",check=True)
                    (tree/"src"/"stockfish").rename(name)
                finally:
                    git("worktree","remove","--force",tree)
            bench = sp.run(["./"+name,"bench"],stdout=sp.DEVNULL,stderr=sp.PIPE,
                           timeout=300,text=True,check=True)
            m = re.search(r"Nodes searched\s*:\s*(\d+)",bench.stderr)
            if not m or int(m[1])<=0:
                raise SystemExit("Missing bench count for "+name)
            counts.append(int(m[1]))
            print(name,rev,"bench",counts[-1],flush=True)
        if counts[0]!=counts[1]:
            raise SystemExit("Bench mismatch, cancelling match")
        return counts[0]


def command(seed, concurrency):
    return [
        "./fastchess","-recover","-repeat","-games","2","-rounds","1000000",
        "-ratinginterval","10","-scoreinterval","10","-autosaveinterval","20",
        "-report","penta=true","-srand",str(seed),
        "-openings","file="+BOOK,"format=epd","order=random","plies=16","start=1",
        "-draw","movenumber=34","movecount=8","score=20","-check-mate-pvs",
        "-concurrency",str(concurrency),
        "-engine","name=Patch64","cmd=./patch64","dir=.",
        "-engine","name=Master","cmd=./master","dir=.",
        "-each","proto=uci","tc=5+0.05","option.Threads=1","option.Hash=16",
        "-sprt","elo0=0","elo1=2","alpha=0.05","beta=0.05","model=normalized",
        "-pgnout","file=games.pgn","min=true","append=true",
    ]


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--concurrency",type=int,default=32)
    args=p.parse_args()
    RUN.mkdir(exist_ok=True)
    os.chdir(RUN)
    lock=Path("lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.set_inheritable(lock.fileno(),True)
    config=Path("config.json")
    if args.resume:
        if not config.is_file():
            raise SystemExit("No saved Fastchess config.json")
        cmd=["./fastchess","-config","file=config.json","stats=true"]
    else:
        if config.exists() or Path("games.pgn").exists():
            raise SystemExit("Match files already exist. Use --resume for an interrupted test.")
        if not 1<=args.concurrency<=len(os.sched_getaffinity(0)):
            raise SystemExit("Invalid concurrency")
        old = REPO / "sprt-64-5s"
        if (old/"match.json").is_file():
            meta = json.loads((old/"match.json").read_text())
            if (meta.get("base"),meta.get("patch"),meta.get("fastchess"),meta.get("book_rev")) == (BASE,PATCH,FC,BOOK_REV):
                for name in ("master","patch64","fastchess",BOOK):
                    if (old/name).is_file() and not Path(name).exists():
                        os.link(old/name,name)
        count=prepare(min(16,len(os.sched_getaffinity(0))))
        cmd=command(secrets.randbelow(2**31-1)+1,args.concurrency)
        Path("match.json").write_text(json.dumps(dict(base=BASE,patch=PATCH,bench=count,
            fastchess=FC,book_rev=BOOK_REV,cmd=cmd),indent=2))
    print("Running in",RUN,flush=True)
    print(" ".join(cmd),flush=True)
    os.execv(cmd[0],cmd)


if __name__=="__main__":
    main()
