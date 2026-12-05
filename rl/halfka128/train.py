"""CPU supervised training of HalfKAv2_hm 128/16/16 using raw BT6 Q labels."""
import argparse
from contextlib import redirect_stdout
import io
import fcntl
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import time

import torch


def check_export(net, feature_set, path, engine):
    import chess
    import nnue_dataset

    board = chess.Board()
    fens = [board.fen()]
    for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
        board.push_uci(move)
        fens.append(board.fen())
    fens.extend(["8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",
                 "8/8/8/4k3/8/4K3/4P3/8 b - - 0 1",
                 "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"])
    maximum = 0.0
    for fen in fens:
        if not chess.Board(fen).is_valid() or chess.Board(fen).is_check():
            raise ValueError(f"Invalid verification FEN {fen}")
        raw = nnue_dataset.make_sparse_batch_from_fens(feature_set, [fen], [0], [0], [0])
        try:
            us, them, wi, wv, bi, bv, result, score, psqt, stacks = raw.contents.get_tensors("cpu")
            with torch.no_grad():
                predicted = net(us, them, wi, wv, bi, bv, psqt, stacks).item() * net.nnue2score
        finally:
            nnue_dataset.destroy_sparse_batch(raw)
        commands = f"setoption name EvalFile value {path}\nposition fen {fen}\neval\nquit\n"
        result = subprocess.run([engine], input=commands, text=True, capture_output=True,
                                check=False, timeout=60)
        if result.returncode:
            raise RuntimeError(
                f"Engine exited {result.returncode} checking {path}:\n"
                f"{result.stdout}\n{result.stderr}"
            )
        match = re.search(r"HalfKA raw evaluation\s+([+-]?\d+)", result.stdout)
        if not match:
            raise RuntimeError(f"Engine export check failed: {result.stdout}\n{result.stderr}")
        error = abs(predicted - int(match.group(1)))
        maximum = max(maximum, error)
    if maximum > 32:
        raise RuntimeError(f"Trainer/engine disagreement {maximum:.2f} internal score units")
    print(f"Export check passed on {len(fens)} positions, max error {maximum:.2f}", flush=True)


def atomic_save(path, data, binary=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if binary:
        torch.save(data, temporary)
    else:
        temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--epoch-size", type=int, default=1048576)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.epoch_size, args.batch_size, args.threads) < 1:
        parser.error("Counts must be positive")
    if args.epoch_size % args.batch_size or not 0 < args.lr < math.inf or not 0 < args.gamma <= 1:
        parser.error("Use full batches, a positive LR, and 0 < gamma <= 1")
    args.data = args.data.resolve(strict=True)
    args.engine = args.engine.resolve(strict=True)
    if not args.data.name.endswith(".q.binpack"):
        parser.error("This recipe expects a raw Q .q.binpack with scores equal to Q * 32000")
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / "trainer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in {"run", "epochs"}}
    config["data_size"] = args.data.stat().st_size
    config["architecture"] = "HalfKAv2_hm^ 128/16/16 stacks=8 psqt=8"
    with args.data.open("rb") as source:
        config["data_header_sha256"] = hashlib.sha256(source.read(1048576)).hexdigest()
    manifest = args.run / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError("Existing run settings differ. Use a new run directory.")
    atomic_save(manifest, config)

    import features
    import model as M
    import nnue_dataset
    from serialize import NNUEWriter

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    feature_set = features.get_feature_set_from_name("HalfKAv2_hm^")
    net = M.NNUE(feature_set, num_ls_buckets=8, num_psqt_buckets=8)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    start_epoch = 0
    checkpoint = args.run / "last.ckpt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        net.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start_epoch = state["epoch"] + 1
        del state
    print(f"Architecture {config['architecture']}; parameters {sum(p.numel() for p in net.parameters()):,}", flush=True)
    print("Teacher target = (stored score / 32000 + 1) / 2. Loss = squared error on expected score.", flush=True)
    print("Fresh initialization uses the upstream material PSQT initialization.", flush=True)
    print("Data streams cyclically. Each epoch is a training budget, with no held-out validation in this recipe.", flush=True)
    if start_epoch == 0:
        initial = args.run / "net-000.nnue"
        net._clip_weights()
        with torch.no_grad(), redirect_stdout(io.StringIO()):
            initial.write_bytes(NNUEWriter(net, "HalfKA 128/16/16 initial", ft_compression="leb128").buf)
        check_export(net, feature_set, initial, args.engine)
    provider = nnue_dataset.SparseBatchProvider(feature_set.name, [str(args.data)], args.batch_size,
                 num_workers=2, filtered=True, random_fen_skipping=0, wld_filtered=False,
                 early_fen_skipping=-1, device="cpu")
    steps = args.epoch_size // args.batch_size
    for epoch in range(start_epoch, args.epochs):
        before = time.monotonic()
        rate = args.lr * args.gamma ** epoch
        for group in optimizer.param_groups:
            group["lr"] = rate
        total = 0.0
        for step in range(steps):
            batch = next(provider)
            us, them, wi, wv, bi, bv, result, score, psqt, stacks = batch
            if not bool((score.abs() <= 32000).all()):
                raise ValueError("Raw Q score outside [-32000, 32000]")
            target = (score / 32000 + 1) / 2
            optimizer.zero_grad(set_to_none=True)
            net._clip_weights()
            predicted = net(us, them, wi, wv, bi, bv, psqt, stacks) * net.nnue2score
            expected = 0.5 * (1 + ((predicted - 270) / 340).sigmoid()
                              - ((-predicted - 270) / 340).sigmoid())
            loss = (expected - target).square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            total += loss.item()
            if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
                print(f"Epoch {epoch + 1}/{args.epochs} step {step + 1}/{steps} loss={total/(step+1):.6f} lr={rate:g}", flush=True)
        net._clip_weights()
        output = args.run / f"net-{epoch + 1:03d}.nnue"
        with torch.no_grad(), redirect_stdout(io.StringIO()):
            writer = NNUEWriter(net, "HalfKAv2_hm 128/16/16 BT6 raw Q supervised", ft_compression="leb128")
            temporary = output.with_suffix(".tmp.nnue")
            temporary.write_bytes(writer.buf)
            temporary.replace(output)
        check_export(net, feature_set, output, args.engine)
        atomic_save(checkpoint, dict(epoch=epoch, state_dict=net.state_dict(), optimizer=optimizer.state_dict(),
                                    rng=torch.get_rng_state()), binary=True)
        summary = dict(epoch=epoch + 1, loss=total/steps, positions=args.epoch_size,
                       steps=steps, lr=rate, seconds=round(time.monotonic()-before, 1), net=str(output))
        atomic_save(args.run / f"epoch-{epoch+1:03d}.json", summary)
        print(json.dumps(summary), flush=True)
    print("Training completed", flush=True)


if __name__ == "__main__":
    main()
