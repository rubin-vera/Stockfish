# Meridian 0.2

One single-threaded UCI engine, three search strategies, one FP32 Tiny Gyal 8 backend. The engine requires the complete neural model. There is no classical evaluation fallback. Static scores use the side-to-move value through a monotone 400 x atanh transform. Reported centipawns are uncalibrated. Terminal results come from chess rules. Capture ordering, SEE, reductions and history remain search heuristics.

## Build

From the root of the meridian branch use Python with NumPy and a modern GCC with C++20, AVX2 and FMA. Use MSYS2 UCRT64 g++ on Windows. The build adapts the pinned Stockfish board source in a private build directory. The standard Stockfish build is unchanged.

```sh
python meridian/build.py
python meridian/inference/run.py /path/to/tinygyal-8.pb.gz --export
python meridian/verify.py /path/to/tinygyal-8.pb.gz
python meridian/bench.py
```

Use [Tiny Gyal 8](https://github.com/dkappe/leela-chess-weights/files/4432261/tinygyal-8.pb.gz) by Dietrich Kappe. The exporter expects the specific architecture used by the [inference benchmark](inference/README.md). It writes tiny.mrd beside the executable. Only load trusted models. The old policy-only file and legacy Light training tools are not used for neural search.

Run ./meridian/meridian or the Windows executable. In a GUI choose Search from the UCI options. Use one search per go command and wait for bestmove before changing settings.

```text
uci
setoption name Search value Prob
isready
position startpos
go evals 10000
```

## Search implementations

| Search | Algorithm | Meaning of depth |
|---|---|---|
| AB (default) | Neural move ordering, iterative PVS, TT, aspiration windows, null move, LMR, quiescence | Nominal plies |
| Prob | PVS with path budget in eighths of a bit. Each move costs minus log2 of its legal softmax probability, clamped to 0.5-5 bits. Captures, promotions, checks and evasions cost at most two bits. Null move and LMR disabled. | Two bits per iteration |
| Hybrid | One AB root pass, then a two-ply PUCT tree with exploration constant 1.6 and full-window AB probes. First probe is quiescence. Probe depth increases with floor(log2(visits+1)). Back up completed results with alternating sign and return the most visited root move. | Iteration 2 adds 16 simulations, each subsequent iteration doubles the increment up to a cap |

The PUCT tree lasts one go command. Hybrid reports an estimated mean score and a two-move tree PV after the first pass. It does not propagate proof bounds through PUCT. All strategies return the last completed iteration on interruption, falling back to a legal move if none completed. Selective search can miss tactics. No strength comparisons or tuning have been performed for 0.2.

## Interfaces and accounting

- [backend.hpp](backend.hpp) defines the interface for current position, up to eight historical frames, legal moves, raw policy logits and scalar value. An empty move list requests just the value. [tiny.hpp](tiny.hpp) handles encoding and calls the [shared native inference code](inference/kernel.hpp). This backend owns process-wide buffers and supports one search worker per process. Run separate processes for matches.
- [search.hpp](search.hpp) owns iteration control, budgets, PV reporting and caches. [ab.hpp](ab.hpp) implements PVS with a pluggable depth rule. [prob.hpp](prob.hpp) defines the probability rule. [hybrid.hpp](hybrid.hpp) allocates AB probes through PUCT.
- The default Hash is 256 MiB. A separate 8,192-slot evaluation cache uses the recent history and halfmove clock. Full predictions can serve value-only requests. A value-only entry needs another query for a policy. Changing strategy, Clear Hash and ucinewgame reset caches.
- Use go evals N for a hard limit on actual network calls, excluding cache hits. This is a Meridian extension. Use go nodes N for search visits, including quiescence, PUCT traversal and TT hits. The final info string includes evals, policy_calls (a subset), nn_hits, simulations, frontiers, nodes and elapsed microseconds. A search may end early on mate, a depth limit or an exhausted Hybrid tree. Other limits include movetime, clocks, increments, depth and infinite with stop.
- Compare on equal time and equal evals separately. Depth and node counts are not comparable across these strategies. The optional paired runner takes two mode names followed by a limit, for example `python meridian/match.py AB Prob evals 10000`. It uses a 16 MiB hash for each process and the twelve smoke-test openings. It does not provide a reliable rating estimate.

## Regression checks

The verification script compares both heads against the raw network using NumPy. The smoke suite checks perft, checkmate, stalemate, stop, clocks, node and query limits and frontier probes. To check that PUCT sibling revisits produce correct ancestor frames, run from meridian/ after building:

```sh
g++ -std=c++20 -O2 -march=native -DNDEBUG -DIS_64BIT -pthread -I ../src history_test.cpp build/board.o build/attacks.o build/movegen.o -o build/history
./build/history
```

GPL-3.0-or-later. See [Copying.txt](../Copying.txt) and [AUTHORS](../AUTHORS). The weights retain their separate terms. Historical match files in this folder refer to Meridian 0.1.
