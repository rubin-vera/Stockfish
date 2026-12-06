"""Outcome-only fine-tuning of the pinned full-size Stockfish master NNUE."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import time

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import atomic_json, games, match_summary, sample_openings, start_engine


HERE = Path(__file__).resolve().parent
HELPERS = HERE.parent / "native128"
ROOT = HERE.parents[1]
NATIVE = ROOT / ".native128"
TRAINER = NATIVE / "nnue-pytorch-3f95157e4f2009dcb49facdbcc9e5945142f685e"
PYTHON = NATIVE / "venv/bin/python"
BATCH = 256
ARCH = [
    "--features", "Full_Threats+PP_3Wide+K32H3^", "--l1", "1024",
    "--l2", "32", "--l3", "32", "--ls-keys", "piececount:queen:pawnhalf:manyoffi",
]
OUTCOMES = [
    "--lambda", "0", "--start-lambda", "0", "--end-lambda", "0",
    "--jitter-lambda-sample", "0", "--jitter-lambda-batch", "0",
    "--lambda-cycle-delta", "0",
]
INITIALIZE = """
from pathlib import Path
import sys
import torch
import tyro
import model as M
from serialize import EstimateConfig

destination, original, *flags = sys.argv[1:]
torch.set_num_threads(1)
config = tyro.cli(EstimateConfig, args=flags).nnue_config
with open(original, "rb") as source:
    reader = M.NNUEReader(source, config.features, config=config.model_config)
config.model_config.ls_remap_table = reader.config.ls_remap_table
net = M.NNUE(config=config)
net.model = reader.model
torch.save(dict(epoch=0, global_step=0, state_dict=net.state_dict()), Path(destination))
"""


def native(*command, **kwargs):
    env = dict(os.environ, TORCH_COMPILE_DISABLE="1")
    return subprocess.run([PYTHON, "-u", *command], cwd=TRAINER, env=env,
                          check=True, **kwargs)


def export(checkpoint, network):
    if not network.exists():
        temp = network.with_suffix(".tmp.nnue")
        native("serialize.py", checkpoint, temp, *ARCH, "--device", "cpu")
        temp.replace(network)


def initialize(args):
    directory = args.run / "round-000"
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "model.ckpt"
    network = directory / "master.nnue"
    if not checkpoint.exists():
        print(f"Importing pretrained master net {args.initial_net}", flush=True)
        temp = checkpoint.with_suffix(".tmp")
        native("-c", INITIALIZE, temp, args.initial_net, *ARCH, *OUTCOMES)
        temp.replace(checkpoint)
    export(checkpoint, network)
    return checkpoint, network


def pack(directory, previous, args, number, packer):
    marker = directory / "positions.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))["positions"]
    sources = [directory] if previous is None else [directory, previous]
    packed = native(HELPERS / "selfplay_binpack.py", "--packer", packer,
                    "--output", directory, "--positions", str(args.positions),
                    "--allow-short-train", "--seed", str(args.seed + number),
                    *sources, stdout=subprocess.PIPE, text=True)
    positions = int(packed.stdout.splitlines()[-1]) // BATCH * BATCH
    if positions < BATCH:
        raise RuntimeError(f"Round {number} had too few positions for one batch")
    atomic_json(marker, {"positions": positions})
    return positions


def load_checkpoint(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def train(directory, previous, args, number, positions):
    import torch

    checkpoint = directory / "model.ckpt"
    if checkpoint.exists():
        return checkpoint
    torch.set_num_threads(1)
    source = load_checkpoint(previous)
    # Preserve weights, optimizer and LR state. Start at the start of the new data pool.
    warm = {key: source[key] for key in ("state_dict", "global_step", "lr_schedulers")
            if key in source}
    warm["epoch"] = 0
    expected_steps = warm["global_step"] + args.epochs * (positions // BATCH)
    warm_path = directory / "resume.ckpt"
    torch.save(warm, warm_path)
    del source, warm
    attempt = Path(mkdtemp(prefix="train-", dir=directory))
    try:
        native("train.py", directory / "train.binpack", *ARCH, *OUTCOMES,
               "--accelerator", "cpu", "--threads", str(args.workers),
               "--num-workers", "2", "--batch-size", str(BATCH),
               "--epoch-size", str(positions), "--max-epochs", str(args.epochs),
               "--seed", str(args.seed + number), "--lr", str(args.lr),
               "--optimizer-name", "adamw", "--no-adamw-fused", "--gamma", "1",
               "--no-filtered", "--no-wld-filtered", "--random-fen-skipping", "0",
               "--early-fen-skipping", "-1", "--soft-early-fen-skipping", "0",
               "--network-save-period", "0", "--no-pin-memory",
               "--resume-from-checkpoint", warm_path,
               "--default-root-dir", attempt)
        candidate = attempt / "training_logs/version_0/checkpoints/last.ckpt"
        saved = load_checkpoint(candidate)
        if (saved["global_step"] != expected_steps
                or "optimizer_state_dict" not in saved["state_dict"]):
            raise RuntimeError(
                f"Incomplete training checkpoint in {attempt}: expected {expected_steps} steps, "
                f"got {saved['global_step']}; "
                f"optimizer state present: {'optimizer_state_dict' in saved['state_dict']}"
            )
        candidate.replace(checkpoint)
    finally:
        warm_path.unlink(missing_ok=True)
    return checkpoint


def drive(args):
    packer = args.run / "pack_outcomes"
    if not packer.exists():
        temp = packer.with_suffix(".tmp")
        subprocess.run(["g++", "-std=c++20", "-O2", "-DNDEBUG", "-march=native",
                        "-I", TRAINER / "data_loader/cpp/lib",
                        HELPERS / "pack_outcomes.cpp", "-o", temp], check=True)
        temp.replace(packer)

    checkpoint, network = initialize(args)
    # Fail before committing to the run if either binary cannot search.
    with ExitStack() as stack:
        for binary, weights in ((args.engine, network), (args.engine, args.initial_net)):
            engine = start_engine(stack, binary, weights)
            if engine.play(chess.Board(), chess.engine.Limit(nodes=100)).move is None:
                raise RuntimeError(f"UCI search failed for {binary}")

    roundtrip_report = args.run / "round-000/roundtrip.json"
    if not roundtrip_report.exists():
        print("Checking imported/exported net against original at equal nodes", flush=True)
        records = games(args.run / "round-000/roundtrip-games", args, network, args.initial_net,
                        2 * args.pairs, args.test_seed, paired=True)
        atomic_json(roundtrip_report, match_summary(records))
    print("Import roundtrip match " + roundtrip_report.read_text(), flush=True)
    previous_data = None
    for number in range(1, args.rounds + 1):
        directory = args.run / f"round-{number:03d}"
        directory.mkdir(exist_ok=True)
        report = directory / "report.json"
        if report.exists():
            checkpoint = directory / "model.ckpt"
            network = directory / "master.nnue"
            previous_data = directory
            if not checkpoint.is_file() or not network.is_file():
                raise FileNotFoundError(f"Missing completed round artifacts in {directory}")
            continue

        started = time.monotonic()
        print(f"Round {number}: generating {args.games} games at {args.nodes} nodes/move",
              flush=True)
        records = games(directory / "selfplay", args, network, network,
                        args.games, args.seed + number)
        outcomes = Counter(record["result"] for record in records)
        del records
        print(f"Self-play outcomes {dict(outcomes)}", flush=True)
        if not (outcomes["1-0"] or outcomes["0-1"]):
            raise RuntimeError("No decisive games in this round's self-play")
        positions = pack(directory, previous_data, args, number, packer)
        if not args.positions or positions < args.positions:
            print(f"Packed {positions:,} positions into full batches", flush=True)
        print(f"Round {number}: training {args.epochs} epochs of {positions:,} positions",
              flush=True)
        checkpoint = train(directory, checkpoint, args, number, positions)
        network = directory / "master.nnue"
        export(checkpoint, network)
        print(f"Round {number}: testing against Stockfish dev", flush=True)
        results = games(directory / "stockfish-test", args, network, args.initial_net,
                        2 * args.pairs, args.test_seed, paired=True)
        metrics = {"round": number, "selfplay": dict(outcomes), "positions": positions,
                   "steps": args.epochs * (positions // BATCH),
                   "stockfish_match": {
                       "nodes": args.nodes,
                       "opponent_nodes": args.nodes,
                       **match_summary(results),
                   },
                   "seconds_this_session": round(time.monotonic() - started, 1)}
        atomic_json(report, metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        previous_data = directory
    print(f"Completed {args.rounds} rounds. Latest net is {network}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=Path.home() / "Stockfish-dev-96b1f64/src/stockfish")
    parser.add_argument("--initial-net", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--nodes", type=int, default=4000)
    parser.add_argument("--positions", type=int, default=65536,
                        help="Maximum positions per epoch. Use 0 to pack all eligible positions.")
    parser.add_argument("--pairs", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-seed", type=int, default=20261204)
    parser.add_argument("--max-plies", type=int, default=512)
    args = parser.parse_args()
    counts = (args.rounds, args.games, args.nodes, args.pairs,
              args.workers, args.epochs, args.max_plies)
    if min(counts) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Use positive counts and a positive finite learning rate")
    if args.positions < 0 or args.positions % BATCH:
        parser.error("--positions must be 0 (uncapped) or a positive multiple of 256")
    for path in (PYTHON, TRAINER / "train.py", args.engine, args.initial_net, args.book):
        if not path.is_file():
            parser.error(f"Missing required file {path}")
    args.engine = args.engine.resolve()
    args.initial_net = args.initial_net.resolve()
    args.opponent_engine = None
    args.test_stockfish = None
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    book = args.book.read_bytes()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in {"rounds", "run", "book", "engine", "test_stockfish",
                             "opponent_engine"}}
    config["checkpoint_resume"] = True
    for name, data in (("book", book), ("engine", args.engine.read_bytes()),
                       ("initial_net", args.initial_net.read_bytes())):
        config[name + "_sha256"] = hashlib.sha256(data).hexdigest()
    args.training_book = args.book = [line for line in book.splitlines() if line.strip()]
    args.opponent_nodes = args.nodes
    args.match_int8 = False

    with (args.run / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another trainer is already using {args.run}")
        manifest = args.run / "config.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != config:
                parser.error("Run configuration changed. Resume with the same flags or use a new run path")
        else:
            # Check that the book supports this workload before generating the first net.
            sample_openings(args.book, args.games, args.seed + 1)
            sample_openings(args.book, args.pairs, args.test_seed)
            atomic_json(manifest, config)
        drive(args)


if __name__ == "__main__":
    main()
