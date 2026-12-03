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
