#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$scripts/../.." && pwd)"
trainer_rev=a7a65f615a2f3477159541fb973f91250789bdaf
trainer="$root/trainer"
python_bin="$HOME/stockfish-native128/.native128/venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo "Expected existing native128 Python at $python_bin" >&2
    exit 1
fi
if [[ ! -f "$root/.prepared" ]]; then
    if [[ -e "$trainer" || -e "$root/engine" ]]; then
        echo "Incomplete setup. Use a fresh installation directory." >&2
        exit 1
    fi
    mkdir -p "$trainer" "$root/engine"
    curl -fL --retry 3 "https://codeload.github.com/official-stockfish/nnue-pytorch/tar.gz/$trainer_rev" -o "$root/trainer.tar.gz"
    tar -xzf "$root/trainer.tar.gz" --strip-components=1 -C "$trainer"
    curl -fL --retry 3 https://codeload.github.com/official-stockfish/Stockfish/tar.gz/refs/tags/sf_17.1 -o "$root/engine.tar.gz"
    tar -xzf "$root/engine.tar.gz" --strip-components=1 -C "$root/engine"
    "$python_bin" "$scripts/prepare.py" "$trainer" "$root/engine"
    touch "$root/.prepared"
fi
export PATH="$(dirname "$python_bin"):$PATH"
cmake -S "$trainer" -B "$trainer/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$trainer/build" -j8
cp "$trainer/build/libtraining_data_loader.so" "$trainer/"
make -C "$root/engine/src" -j8 build ARCH=x86-64-avx2 EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF
cp "$scripts/train.py" "$trainer/halfka_train.py"
if [[ -f "$scripts/quantized_check.py" ]]; then
    cp "$scripts/quantized_check.py" "$trainer/quantized_check.py"
fi
printf 'Ready. Trainer %s, engine %s\n' "$trainer/halfka_train.py" "$root/engine/src/stockfish"
