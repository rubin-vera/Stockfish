"""Build the independent Meridian UCI executable from a checkout of this branch."""
import os
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
src = here.parent / "src"
build = here / "build"
build.mkdir(exist_ok=True)
os.chdir(here)
# The stock board implementation references the stock UCI printer, tablebase
# diagnostics and optional search-history prefetches. Omit just those in a
# private translation unit. The checkout and normal Stockfish build stay intact.
s = (src / "position.cpp").read_text()
for header in ("history.h", "syzygy/tbprobe.h", "uci.h"):
    s = s.replace('#include "' + header + '"', '')
s = s[:s.index("// Returns an ASCII")] + s[s.index("// Implements Marcel"):]
s = re.sub(r"    if \(history\)\s*\{[^{}]*\}", "    (void)history;", s)
s = s.replace("UCIEngine::square(ep_square())",
              "std::string{char('a'+file_of(ep_square())),char('1'+rank_of(ep_square()))}")
board = build / "board.cpp"
if not board.exists() or board.read_text() != s:
    board.write_text(s)
flags = ["-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-DIS_64BIT", "-pthread", "-I", str(src)]
if sys.platform == "win32":
    flags += ["-static", "-Wl,--stack,16777216"]
cxx = os.environ.get("CXX", "g++")
objects = []
for f in (board, src/"attacks.cpp", src/"movegen.cpp", here/"engine.cpp"):
    obj = build / (f.stem + ".o")
    deps = [f, Path(__file__), *src.glob("*.h"), *here.glob("*.hpp"), *here.glob("inference/*.hpp")]
    if not obj.exists() or any(p.stat().st_mtime > obj.stat().st_mtime for p in deps):
        subprocess.run([cxx, *flags, "-c", f, "-o", obj], check=True)
    objects.append(obj)
subprocess.run([cxx, *flags, *objects, "-o", "meridian"], check=True)
