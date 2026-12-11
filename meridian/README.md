# Meridian 0.1

An experimental single-threaded chess engine for testing CPU policy networks inside alpha-beta. This branch adds an independent UCI program in `meridian/`. The stock engine and normal Stockfish build are unchanged. The board, attack tables, legal move generator, make/unmake, SEE and repetition handling come from Stockfish at def601cc156f7d41f9ddea76d74515eddf232aaf. The search, evaluation, inference and tools live here.

## Build and play

Use 64-bit GCC with C++20 support (GCC 13+ recommended) and Python 3.10+. On Windows, use MSYS2 UCRT64 g++ on PATH. On Linux, install g++ and python3. Run from the repository root.

```sh
python3 meridian/build.py
python3 meridian/convert.py
python3 meridian/bench.py
./meridian/meridian
```

Use `python` and `.\meridian\meridian.exe` in PowerShell. The binary is optimized for the build CPU. Rebuild on each new architecture. The build script generates an isolated board translation unit from this pinned revision, omitting debug output and optional search history prefetching. Check the adaptation if updating Stockfish.

The converter downloads [Tiny Gyal 8 by Dietrich Kappe](https://github.com/dkappe/leela-chess-weights/files/4432261/tinygyal-8.pb.gz) if needed and verifies the download SHA-256. To use existing weights, run `python3 meridian/convert.py /path/to/tinygyal-8.pb.gz`. The model is separate from the repository. The default is Leela when a valid policy.mrd is beside the executable, otherwise Light. Check the Policy line in the UCI handshake. No GPU, BLAS library or Python service is needed while playing.

```text
uci
isready
position startpos moves e2e4 c7c5
go movetime 5000
```

Wait for bestmove. For continuous analysis use `go infinite`, then `stop`. A desktop chess GUI can run the executable directly. Standard chess only. Supported limits include depth, nodes, movetime and clocks with increments and movestogo. Clock allocation is a simple baseline. No pondering, Chess960, MultiPV, tablebases or SMP.

## How the search spends CPU time

* Iterative deepening with aspiration windows, fail-soft principal variation search, mate scores normalized for TT storage, null-move pruning, late-move reductions with re-search and check-aware quiescence.
* At the root and at nodes with at least PolicyDepth plies remaining, query a policy on cache misses. Forced moves skip inference. Order the TT move first and combine logits with capture and history bonuses. There is no policy probability cutoff. The prior affects reductions through move order.
* Deeper in the tree, use static exchange evaluation, captures, killers and quiet history. Leaf evaluation blends hand-built middlegame and endgame piece-square scores, material, pawn structure, bishop pair and tempo. The first version deliberately isolates policy. There is no Stockfish NNUE or Leela value evaluation.
* Tiny Gyal uses a native FP32 residual tower with squeeze-and-excitation. The converter folds batch normalization and drops the value head. Compute only the final policy logits for legal moves. Input includes up to eight known boards, rank-flipped for Black, repetition flags, castling rights and rule-50 count. Missing boards are zero-filled. A FEN alone cannot restore prior history. Use moves for full history.
* The transposition table defaults to 32 MiB. A separate 4,096-entry policy cache keys on position, rule-50 and known history in Leela mode. As with other selective engines, TT bounds are approximate across different repetition histories.
* Each main or quiescence visit counts once, including TT hits. The final info string reports qnodes, static eval calls, policy calls, policy cache hits, TT cutoffs, microseconds and NPS. A policy call scores one board. Search NPS cannot be equated to Lc0 neural evaluations per second.

## Experiments

| UCI option | Settings |
|---|---|
| Policy | Leela, Light or Off. Off retains all conventional ordering. |
| PolicyDepth | 1 to 99, default 7. Larger numbers use fewer neural calls. 99 effectively limits inference to the root. |
| PolicyFile | Converted .mrd path. Set Policy to Leela after loading. |
| Hash | 1 to 1024 MiB. Clear Hash also resets histories and policy cache. |

Use `policy` after position to inspect raw legal logits, `perft 5` to check move generation and `status` for game status. The latter treats claimable threefold and 50-move draws as automatic and recognizes bare kings and lone-minor dead positions. It does not implement every possible dead position.

```sh
python3 meridian/bench.py 9 3
python3 meridian/verify.py meridian/tinygyal-8.pb.gz
python3 meridian/match.py nodes 25000 > nodes.jsonl
python3 meridian/match.py movetime 20 > timed.jsonl
```

The optional verification script needs NumPy. It checks the native logits against an unfused NumPy implementation that shares protobuf decoding. This is an internal numerical check, not an external Lc0 binary comparison. Do not run the tests with Python assertions disabled.

### First measurements

Intel Core i5-6400, one search thread, Windows, GCC 16.2, 32 MiB hash. Median aggregate search time across three passes, eight positions, cold tables per position, depth 9. The depth was chosen for a quick local comparison. Counts are deterministic for this build. Times will vary.

| Policy | Nodes | Network calls | Elapsed | MNPS |
|---|---:|---:|---:|---:|
| Off | 2,843,822 | 0 | 1.360 s | 2.09 |
| Light at 6 | 3,046,968 | 447 | 1.419 s | 2.15 |
| Leela at 4 | 3,070,533 | 3,672 | 2.662 s | 1.15 |
| Leela at 5 | 2,774,974 | 1,197 | 1.707 s | 1.63 |
| Leela at 6 | 3,005,833 | 453 | 1.522 s | 1.98 |
| Leela at 7 | 2,736,235 | 136 | 1.356 s | 2.02 |
| Leela root only | 2,690,881 | 8 | 1.487 s | 1.81 |

See [raw output](bench-depth9.txt). At 7, 2,303,331 visits were quiescence nodes. The difference in elapsed time between Off and 7 is too small to call. The most frequent neural setting was expensive. The default was selected on these positions and needs testing on unseen openings.

In 12 color-reversed opening pairs at [25,000 nodes per move](match-25k.jsonl), Leela at 7 scored 10 wins, 7 draws, 7 losses against Off (56.25%, pentanomial [0,3,4,4,1]). At [20 ms per move](match-20ms.jsonl) the score was 7 wins, 8 draws, 9 losses (45.83%, [1,4,4,2,1]). The same book was used twice. Two timed games reached the 240-ply post-opening cap and counted as draws. These are smoke tests. No reliable Elo gain has been established. A useful next test is a much larger paired UHO match with increment, a fixed reference binary and uncertainty computed across opening pairs.

### Training and new networks

Light is an embedded 64-input, 32-hidden-unit ReLU move scorer. The first feature slot is reserved for the training label and stays zero during inference. Trained on 37,881 positions from 495 short games generated with Stockfish dev d156a6ff, MultiPV 3, 400 nodes per move and random exploration. On 3,974 positions in 55 held-out games excluding exact training FENs, top-1 agreement with the teacher was 28.1% and top-3 was 52.4%. This evaluates imitation only.

```sh
python3 meridian/collect.py /path/to/stockfish games.jsonl 550
python3 meridian/train.py games.jsonl
python3 meridian/build.py
```

Training requires NumPy and replaces policy.hpp. The collector needs a Stockfish binary with its matching NNUE available. To test a new Leela network use `convert.py model.pb.gz custom.mrd`. The supported family is LINEAR16, classical 112-plane, ReLU, residual with or without SE, two 3x3 convolutional policy layers. Attention, canonical input variants, dense policy heads and other activations require additional code. Use trusted local models.

GPL-3.0-or-later. See [Copying.txt](../Copying.txt) and [AUTHORS](../AUTHORS) for the Stockfish license and credits. Network weights are separate and retain their own terms.
