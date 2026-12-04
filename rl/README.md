# Stockfish 19 outcome-only RL

This branch uses Stockfish search with an experimental 768 → 128 → 128 → 1
evaluator. It has 115,073 parameters and incremental FP32 first-layer updates.
Existing SFRL128 checkpoints are compatible. The stock build still obtains the
upstream NNUE for the normal Stockfish startup machinery.

From the repository root on Ubuntu x86-64 with AVX2:

```sh
bash rl/setup.sh
.venv/bin/python rl/run.py --engine src/stockfish --run runs/experiment \
  --nodes 1000 --games 1000 --pairs 100 --workers 8 --rounds 1
```

Re-run with a higher round count to resume. Each round trains for two epochs
using game outcomes from the current and preceding rounds. Adam uses a fixed
0.001 learning rate and carries its state between rounds. Existing checkpoints
without optimizer state initialize Adam at the next training round.

Each checkpoint plays the previous checkpoint and, every tenth round, plays
the checkpoint from ten rounds earlier at five times the usual match size.
Reports store paired score intervals, direct Elo differences and cumulative
Elo. The cumulative estimate is undefined after a match with no finite
estimate. Earlier reports are reused on resume.

## Bring over an existing VM run

Clone this branch next to the original pilot directory. Stop the old runner
between rounds, build the new engine, then install it at the old binary path
to preserve the engine path stored in the run settings. Use the new runner
from the old working directory with the original arguments and virtual
environment. Existing games and checkpoints can stay where they are.

```sh
cd ~/stockfish-tiny-rl
make -C src -j8 build ARCH=x86-64-avx2
cd ~/stockfish-rl-pilot
cp Stockfish/src/stockfish Stockfish/src/stockfish.before-tiny-rl
install -m 755 "$HOME/stockfish-tiny-rl/src/stockfish" Stockfish/src/stockfish.next
mv Stockfish/src/stockfish.next Stockfish/src/stockfish
# Then rerun your prior command using ~/stockfish-tiny-rl/rl/run.py.
```

Set STOCKFISH_RL_FULL_REFRESH=1 for an A/B throughput benchmark. Both modes
require STOCKFISH_RL_WEIGHTS to point to the same exported checkpoint when
launching the engine directly. Leave the variable for full refresh unset in
normal training.

## Opening-book tests and direct checkpoint matches

Use the pinned Fishtest UHO book with Python's standard library:

```sh
python3 -c 'from urllib.request import urlretrieve; urlretrieve("https://raw.githubusercontent.com/official-stockfish/books/37751b08db745aa02babfa74056dd1168b9da803/UHO_Lichess_4852_v1.epd.zip", "uho.zip")'
python3 -m zipfile -e uho.zip books
```

For a new training run, add `--book books/UHO_Lichess_4852_v1.epd`. Self-play
still starts with six random plies. Book settings are recorded by SHA-256 and
are fixed per run directory. Use the same seed and book for corresponding
matches. Each match draws distinct legal, non-terminal EPD positions and
plays two games per opening with colors reversed.

To compare two saved checkpoints without generating training games:

```sh
.venv/bin/python rl/run.py --engine src/stockfish \
  --match runs/002-4k-persistent-adam/net-020.bin runs/001-1k-persistent-adam/net-020.bin \
  --run runs/match-4k-vs-1k-r20-uho --book books/UHO_Lichess_4852_v1.epd \
  --pairs 500 --nodes 1000 --workers 8
```

The first checkpoint is the one whose score and Elo are reported. The
`pentanomial` array lists the counts of pairs scoring 0, 0.5, 1, 1.5 and 2
points. The confidence interval resamples complete pairs, and the Elo point
estimate is the standard logistic conversion of the game score. Incomplete
pairs are excluded and counted separately. Re-run the same command to resume.

## Book starts for self-play

For a new experiment, add `--training-book books/UHO_Lichess_4852_v1.epd`.
Self-play draws a new, seeded sample of distinct positions each round and
plays one game per position. Game logs save the starting FEN, and training
derives labels from the final result. Set `--seed` to reproduce the opening
draws. Keep the run directory and settings to resume. The training book's
SHA-256 is stored in the run settings.

`--book` still selects the evaluation book independently. You can use the
same EPD file for both options, with separate sampling seeds. Use a separate,
non-overlapping book for a strictly held-out strength test.

## Play against an official Stockfish binary

Build or download an official Stockfish executable separately, with its default
network. To compare at equal nodes using color-reversed UHO openings:

```sh
STOCKFISH_RL_INT8=1 .venv/bin/python -u rl/run.py --engine src/stockfish \
  --match-stockfish runs/experiment/net-020.bin "$HOME/Stockfish-dev/src/stockfish" \
  --run runs/match-vs-stockfish-dev --book books/UHO_Lichess_4852_v1.epd \
  --pairs 500 --nodes 4000 --workers 8 --seed 20261204
```

The custom evaluator plays first in the report. The official opponent uses its
own default network. The run settings pin both executable hashes, the custom
checkpoint, and the book for resume. A sweep leaves the Elo estimate undefined.

To use a common opponent throughout training, add
`--test-stockfish "$HOME/Stockfish-dev/src/stockfish"` to the training command.
Each new checkpoint plays `--pairs` color-reversed pairs at 4000 nodes per
move against 400 nodes per move for the official opponent, independent of the
self-play budget. All rounds use the same seeded test openings. The report's
`stockfish_match` is a direct result, so it is never added to a cumulative
ladder. This option replaces previous-checkpoint and anchor matches.

An existing training run can switch once by adding this option while keeping
its other settings. Completed reports stay available, and incomplete
checkpoint matches under the old protocol are not reused. Subsequent resumes
must specify the same test binary and inference mode.
