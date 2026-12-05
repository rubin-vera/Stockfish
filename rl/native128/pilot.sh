#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )) || { [[ -z ${PILOT_DATA_DIR:-} ]] && (( $# < 2 )); }; then
    echo "Usage: bash rl/native128/pilot.sh OUTPUT_DIR ROUND_DIR [ROUND_DIR ...]" >&2
    echo "Or set PILOT_DATA_DIR to reuse populated train and validation binpacks." >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output="$(realpath -m -- "$1")"
shift
rounds=()
data="$output"
if [[ -n ${PILOT_DATA_DIR:-} ]]; then
    data="$(realpath -e -- "$PILOT_DATA_DIR")"
    if (( $# != 0 )) || [[ ! -s "$data/train.binpack" || ! -s "$data/validation.binpack" ]]; then
        echo "PILOT_DATA_DIR requires both binpacks and no round arguments." >&2
        exit 2
    fi
else
    for round in "$@"; do
        rounds+=("$(realpath -e -- "$round")")
    done
fi

threads=${THREADS:-8}
positions=${POSITIONS:-32768}
epochs=${EPOCHS:-2}
batch=256
if [[ ! $positions =~ ^[1-9][0-9]*$ ]] || (( positions < batch || positions % batch )); then
    echo "POSITIONS must be a positive multiple of 256" >&2
    exit 2
fi
mkdir -p -- "$(dirname "$output")"
if ! mkdir -- "$output"; then
    echo "Choose a new output directory for the pilot." >&2
    exit 2
fi

trainer_rev=3f95157e4f2009dcb49facdbcc9e5945142f685e
trainer="$root/.native128/nnue-pytorch-$trainer_rev"
venv="$root/.native128/venv"
py="$venv/bin/python"
features=(--features 'Full_Threats+PP_3Wide+K32H3^' --l1 128 --l2 32 --l3 32
          --ls-keys 'piececount:queen:pawnhalf:manyoffi')

if [[ ! -f "$trainer/.ready" ]]; then
    mkdir -p "$trainer"
    curl -fL "https://codeload.github.com/official-stockfish/nnue-pytorch/tar.gz/$trainer_rev" \
        -o "$trainer/source.tar.gz"
    tar -xzf "$trainer/source.tar.gz" -C "$trainer" --strip-components=1
    touch "$trainer/.ready"
fi

if [[ ! -f "$venv/.ready" ]]; then
    python3 -m venv "$venv"
    "$py" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    "$py" -m pip install 'python-chess==0.31.4' 'torchmetrics>=1.8.2' \
        matplotlib numpy psutil schedulefree scipy tensorboard tyro
    if ! command -v cmake >/dev/null; then
        "$py" -m pip install cmake
    fi
    touch "$venv/.ready"
fi
export PATH="$venv/bin:$PATH"

make -C "$root/src" -j"$threads" build ARCH=x86-64-avx2 EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF
cmake -S "$trainer/data_loader/cpp" -B "$trainer/build" \
    -DCMAKE_BUILD_TYPE=Release -DLIB_COPY_DIR="$trainer"
cmake --build "$trainer/build" --target training_data_loader -j"$threads"

if [[ "$data" == "$output" ]]; then
    packer="$output/pack_outcomes"
    g++ -std=c++20 -O2 -DNDEBUG -march=native -I "$trainer/data_loader/cpp/lib" \
        "$root/rl/native128/pack_outcomes.cpp" -o "$packer"
    "$py" "$root/rl/native128/selfplay_binpack.py" --packer "$packer" --output "$output" \
        --positions "$positions" "${rounds[@]}"
else
    printf 'Reusing binpacks from %s\n' "$data"
fi

if ! "$py" -c 'import pathlib,sys,sysconfig; sys.exit(not (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file())'; then
    echo "Python development headers are missing. Running PyTorch in eager mode."
    export TORCH_COMPILE_DISABLE=1
fi
cd "$trainer"
"$py" -u train.py "$data/train.binpack" "${features[@]}" \
    --accelerator cpu --threads "$threads" --num-workers 2 \
    --batch-size "$batch" --epoch-size "$positions" --max-epochs "$epochs" \
    --seed 42 --init-seed 42 --lr 0.001 --optimizer-name adamw --no-adamw-fused --gamma 1 \
    --lambda 0 --start-lambda 0 --end-lambda 0 --jitter-lambda-sample 0 --jitter-lambda-batch 0 --lambda-cycle-delta 0 \
    --no-filtered --no-wld-filtered --random-fen-skipping 0 \
    --early-fen-skipping -1 --soft-early-fen-skipping 0 \
    --network-save-period 0 --no-pin-memory --default-root-dir "$output"

checkpoint="$output/training_logs/version_0/checkpoints/last.ckpt"
net="$output/native128.nnue"
"$py" -u serialize.py "$checkpoint" "$net" "${features[@]}" --device cpu
"$py" -u cross_check_eval.py --net "$net" --data "$data/validation.binpack" \
    --engine "$root/src/stockfish" --device cpu --count 64 --max-error 5 "${features[@]}"

printf 'Validated network: %s\n' "$net"
printf 'setoption name EvalFile value %s\nbench 16 1 1000 default nodes\nquit\n' "$net" \
    | "$root/src/stockfish"
