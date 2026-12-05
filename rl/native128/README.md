# Native Stockfish NNUE pilot at L1=128

This branch is based on Stockfish dev 96b1f64. It changes only the width of the
native evaluator: L1=128, L2=32, L3=32. The native FullThreats, PP_3Wide and
K32H3 features, 192 stack keys, incremental update code and quantized inference
are the original Stockfish implementations. Use an exported 128-wide .nnue
with the EvalFile UCI option.

## CPU pilot from the existing self-play logs

Requirements are Ubuntu x86-64 with AVX2, a C++20 compiler, make, Python with
venv support and curl. The script builds this engine, sets up a separate CPU
PyTorch environment and builds the pinned upstream trainer's native loader.
It installs CMake into the virtual environment if CMake is missing.

From the branch checkout:

```bash
old="$HOME/stockfish-tiny-rl/runs/009-16k-int8-book-8k-nodes"
bash rl/native128/pilot.sh runs/010-native-threats-128-pilot \
  "$old/round-029" "$old/round-030"
```

The script uses seeded game-level sampling and takes every third position
that occurs before a move, skipping positions where the side to move is in
check. It samples 32,768 training and 1,024 validation positions by default,
using separate games for the two sets. The saved game result is scored from
the side to move. The required binpack score field contains zero and the
trainer's teacher weighting and lambda jitter are disabled. The native
network starts from random initialization.

The pilot runs two CPU epochs at batch size 256, exports native128.nnue,
checks engine scores against the upstream trainer on validation positions,
and runs a short Stockfish benchmark. Override POSITIONS (a multiple of 256),
EPOCHS and THREADS with environment variables. Keep the first run small to
measure throughput. Use a fresh output directory for another pilot. Training
checkpoints are written below training_logs. The pilot uses existing
self-play games. It does not run a new alternating self-play loop.

## Match the exported native net against the pinned dev reference

Use the existing tiny-run Python virtual environment to launch the shared
match runner. For the first test, use 500 paired UHO openings:

```bash
"$HOME/stockfish-tiny-rl/.venv/bin/python" -u rl/run.py \
  --engine src/stockfish \
  --match-stockfish runs/010-native-threats-128-pilot/native128.nnue \
    "$HOME/Stockfish-dev-96b1f64/src/stockfish" \
  --run runs/match-native128-pilot-vs-stockfish-dev \
  --book "$HOME/stockfish-tiny-rl/books/UHO_Lichess_4852_v1.epd" \
  --pairs 500 --nodes 4000 --opponent-nodes 400 --workers 8 --seed 20261204
```

The native engine reads .nnue weights through EvalFile. The older custom .bin
checkpoints still use the tiny-engine runner path and require the tiny binary.

If Python development headers are missing, the pilot uses PyTorch eager
execution. If a previous run already generated both binpacks, use
`PILOT_DATA_DIR=path/to/prior-output bash rl/native128/pilot.sh new-output`
to reuse them. Use the same POSITIONS value if the dataset was generated
with a custom cap.

The pilot explicitly sets both lambda schedule endpoints to zero. The pinned
trainer initializes the endpoint defaults to 1 before command-line parsing,
so setting only --lambda 0 is insufficient. Look for lambda=0.00000 in the
training progress output.
