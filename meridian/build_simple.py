"""Build a separate single-thread UCI engine from vondele/Stockfish simpleEval."""
import os, shutil, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]).resolve() / "src"
build = here / "build" / "simple"
build.mkdir(parents=True, exist_ok=True)
for pattern in ("*.cpp", "*.h", "syzygy/*.cpp", "syzygy/*.h"):
    for path in source.glob(pattern):
        out = build / path.relative_to(source)
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, out)
os.chdir(build)

def patch(file, old, new, count=1):
    p = Path(file)
    s = p.read_text()
    if s.count(old) != count:
        raise RuntimeError(f"Unexpected {file}, use vondele/Stockfish simpleEval")
    p.write_text(s.replace(old, new))

patch("position.h", "  int        repetition;", "  int        repetition;\n  unsigned char neuralBoard[64];")
patch("position.h", "public:", "public:\n  const StateInfo* neuralState() const { return st; }")
snapshot = "for (int i=0; i<64; ++i) st->neuralBoard[i] = board[i];"
patch("position.cpp", "  set_state(st);", "  set_state(st);\n  " + snapshot)
patch("position.cpp", "  st->repetition = 0;", "  " + snapshot + "\n  st->repetition = 0;", 2)
patch("evaluate.cpp","Value Eval::evaluate(const Position& pos) {","Value neuralValue(const Position&);\nValue Eval::evaluate(const Position& pos) {")
patch("evaluate.cpp", "return Evaluation<NO_TRACE>(pos).value();",
      "return neuralValue(pos);")
patch("uci.cpp", 'sync_cout << Eval::trace(pos) << sync_endl;',
      'sync_cout << "neural " << int(Eval::evaluate(pos)) << sync_endl;')
# Tiny Gyal scratch buffers are single-threaded.
patch("ucioption.cpp", 'Option(1, 1, 512, on_threads)', 'Option(1, 1, 1, on_threads)')
# The original 1024-call timer interval overshoots short controls with NN evaluation.
patch("search.cpp", "int(Limits.nodes / 1024)) : 1024;", "int(Limits.nodes / 1024)) : 8;")
# Count only actual calls to the neural worker. Reset before each UCI search.
patch("search.cpp", "void MainThread::search() {",
      "unsigned long long neuralCalls = 0;\nvoid MainThread::search() {\n  neuralCalls = 0;")
patch("search.cpp", '  sync_cout << "bestmove "',
      '  sync_cout << "info string simple nodes " << Threads.nodes_searched()'
      ' << " evals " << neuralCalls << sync_endl;\n  sync_cout << "bestmove "')
shutil.copyfile(here/"simple_nn.cpp", "simple_nn.cpp")
patch("simple_nn.cpp", "    worker.run(0);",
      "    extern unsigned long long neuralCalls;\n    ++neuralCalls;\n    worker.run(0);")
cxx = os.environ.get("CXX", "g++")
flags = ["-O3","-march=native","-pthread","-DNDEBUG","-DIS_64BIT","-DUSE_POPCNT","-DUSE_PEXT","-I.", "-I"+str(here)]
def compile_one(p):
    obj = p.stem+".o"
    std = "-std=c++20" if p.stem == "simple_nn" else "-std=c++17"
    subprocess.run([cxx, std, *flags, "-c", p, "-o", obj], check=True)
    return obj
files = sorted(Path(".").glob("*.cpp")) + [Path("syzygy/tbprobe.cpp")]
with ThreadPoolExecutor(min(8,os.cpu_count() or 1)) as pool:
    objs = list(pool.map(compile_one, files))
subprocess.run([cxx, *flags, *objs, *(["-static"] if os.name=="nt" else []),
                "-o", here/"simple_nn"],check=True)
