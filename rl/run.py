"""Outcome-only self-play for the Stockfish tiny evaluator."""
import argparse
import array
import multiprocessing
import sys
import time
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
from contextlib import ExitStack

import chess
import chess.engine


STOCKFISH_TEST_NODES = 4000
STOCKFISH_TEST_OPPONENT_NODES = 400

def start_engine(stack, binary, weights, int8=None):
    env = os.environ.copy()
    native_weights = weights is not None and Path(weights).suffix.lower() == ".nnue"
    if weights is None or native_weights:
        for key in ("WEIGHTS", "INT8", "FULL_REFRESH", "PROFILE"):
            env.pop(f"STOCKFISH_RL_{key}", None)
    else:
        env["STOCKFISH_RL_WEIGHTS"] = str(weights)
    if int8 is not None:
        env.pop("STOCKFISH_RL_INT8", None)
        if int8:
            env["STOCKFISH_RL_INT8"] = "1"
    engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(binary), env=env))
    options = {"Threads": 1, "Hash": 16}
    if native_weights:
        options["EvalFile"] = str(weights)
    engine.configure(options)
    return engine


def sample_openings(book, count, seed):
    rng = random.Random(seed)
    remaining = len(book)
    swaps = {}
    selected = []
    seen = set()
    while remaining and len(selected) < count:
        index = rng.randrange(remaining)
        row = book[swaps.get(index, index)]
        remaining -= 1
        last = swaps.pop(remaining, remaining)
        if index != remaining:
            swaps[index] = last
        fields = row.split(None, 4)
        if len(fields) < 4 or row.lstrip().startswith(b"#"):
            continue
        try:
            epd = b" ".join(fields[:4]).decode("ascii").split(";")[0]
            board = chess.Board(epd + " 0 1")
        except ValueError:
            continue
        fen = board.fen()
        if fen not in seen and board.is_valid() and not board.is_game_over():
            seen.add(fen)
            selected.append(fen)
    if len(selected) < count:
        raise ValueError(f"Opening book has only {len(selected)} usable distinct positions, need {count}")
    return selected


def play_shard(path, binary, net, opponent, budget, seed, ids, paired, max_plies, starts, match_int8, opponent_engine, opponent_nodes):
    with ExitStack() as stack:
        primary = start_engine(stack, binary, net, True if match_int8 else None)
        other = primary
        if opponent_engine is not None:
            other = start_engine(stack, opponent_engine, None)
        elif opponent != net or match_int8:
            other = start_engine(stack, binary, opponent, False if match_int8 else None)
        for game_id in ids:
            prefix = []
            opening_id = game_id // 2 if paired else game_id
            fen = starts[opening_id] if starts else None
            if fen:
                board = chess.Board(fen)
            else:
                opening = random.Random(seed + (game_id // 2 if paired else game_id))
                while True:
                    board = chess.Board()
                    prefix.clear()
                    for _ in range(6):
                        legal = list(board.legal_moves)
                        if not legal:
                            break
                        move = opening.choice(legal)
                        prefix.append(move.uci())
                        board.push(move)
                    if len(prefix) == 6 and not board.is_game_over():
                        break

            moves = []
            token = object()
            primary_white = game_id % 2 == 0
            outcome = board.outcome(claim_draw=True)
            while outcome is None and len(moves) < max_plies:
                primary_turn = board.turn == primary_white
                engine = primary if primary_turn else other
                nodes = budget if primary_turn or opponent_nodes is None else opponent_nodes
                move = engine.play(board, chess.engine.Limit(nodes=nodes), game=token).move
                if move is None:
                    raise RuntimeError("Stockfish returned no move in a live position")
                moves.append(move.uci())
                board.push(move)
                outcome = board.outcome(claim_draw=True)

            yield_record = dict(id=game_id, prefix=prefix, moves=moves,
                                result=outcome.result() if outcome else "*")
            if fen:
                yield_record["fen"] = fen
            # Each worker owns its shard file. Completed games survive interruption.
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(yield_record) + "\n")
                file.flush()
                os.fsync(file.fileno())


def read_records(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    whole = raw[:raw.rfind(b"\n") + 1]
    if whole != raw:
        with path.open("r+b") as file:
            file.truncate(len(whole))
    return [json.loads(line) for line in whole.splitlines()]


def games(folder, args, net, opponent, count, seed, paired=False):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"worker-{i}.jsonl" for i in range(args.workers)]
    records = {r["id"]: r for path in paths for r in read_records(path)}
    missing = sorted(set(range(count)) - records.keys())
    if missing:
        book = args.book if paired else args.training_book
        starts = sample_openings(book, count // 2 if paired else count, seed) if book is not None else None
        nodes = STOCKFISH_TEST_NODES if paired and args.test_stockfish else args.nodes
        opponent_nodes = STOCKFISH_TEST_OPPONENT_NODES if paired and args.test_stockfish else args.opponent_nodes
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = [
                pool.submit(play_shard, path, args.engine, net, opponent, nodes,
                            seed, missing[i::args.workers], paired, args.max_plies, starts,
                            args.match_int8, args.opponent_engine if paired else None, opponent_nodes)
                for i, path in enumerate(paths) if missing[i::args.workers]
            ]
            for future in concurrent.futures.as_completed(pending):
                future.result()
        records = {r["id"]: r for path in paths for r in read_records(path)}
    return [records[i] for i in range(count)]


def model():
    from torch import nn
    return nn.Sequential(nn.Linear(768, 128), nn.Hardtanh(0, 1),
                         nn.Linear(128, 128), nn.Hardtanh(0, 1), nn.Linear(128, 1))


def export(net, path):
    blocks = [net[0].weight.T, net[0].bias, net[2].weight,
              net[2].bias, net[4].weight, net[4].bias]
    values = array.array("f")
    for block in blocks:
        values.extend(block.detach().reshape(-1).tolist())
    if sys.byteorder != "little":
        values.byteswap()
    payload = b"SFRL128!" + values.tobytes()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def features(board):
    flipped = board.turn == chess.BLACK
    return [
        64 * (6 * ((piece.color == chess.BLACK) ^ flipped) + piece.piece_type - 1)
        + (square ^ (56 if flipped else 0))
        for square, piece in board.piece_map().items()
    ]


def examples(records):
    for record in records:
        outcome = record["result"]
        if outcome == "*":
            continue
        board = chess.Board(record["fen"]) if "fen" in record else chess.Board()
        for move in record["prefix"]:
            board.push_uci(move)
        for ply, move in enumerate(record["moves"]):
            if ply % 3 == 0:
                target = 0 if outcome == "1/2-1/2" else (
                    1 if (outcome == "1-0") == board.turn else -1
                )
                yield features(board), target
            board.push_uci(move)


def train(net, records, seed, optimizer):
    import torch

    samples = list(examples(records))
    if not samples or all(target == 0 for _, target in samples):
        raise RuntimeError("No decisive training examples. Increase games/nodes or try a new seed/run.")
    rng = random.Random(seed)
    losses = []
    for _ in range(2):
        rng.shuffle(samples)
        for offset in range(0, len(samples), 256):
            batch = samples[offset:offset + 256]
            x = torch.zeros(len(batch), 768)
            rows = [i for i, (indices, _) in enumerate(batch) for _ in indices]
            cols = [j for indices, _ in batch for j in indices]
            x[rows, cols] = 1
            y = torch.tensor([target for _, target in batch], dtype=torch.float32)
            loss = (net(x).squeeze(1).tanh() - y).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return len(samples), statistics.mean(losses)


def match_summary(records):
    pairs = []
    pentanomial = [0] * 5
    wins = draws = losses = 0
    for i in range(0, len(records), 2):
        results = [records[i]["result"], records[i + 1]["result"]]
        if "*" in results:
            continue
        scores = [0.5 if result == "1/2-1/2" else float(result == win)
                  for result, win in zip(results, ("1-0", "0-1"))]
        wins += scores.count(1)
        draws += scores.count(0.5)
        losses += scores.count(0)
        pair_points = sum(scores)
        pentanomial[int(2 * pair_points)] += 1
        pairs.append(pair_points / 2)
    summary = dict(wins=wins, draws=draws, losses=losses, pairs=len(pairs),
                   excluded_pairs=len(records) // 2 - len(pairs),
                   pentanomial=pentanomial)
    if pairs:
        score = statistics.mean(pairs)
        summary["score"] = score
        summary["elo"] = 400 * math.log10(score / (1 - score)) if 0 < score < 1 else None
    if len(pairs) >= 2:
        rng = random.Random(42)
        means = sorted(statistics.mean(rng.choices(pairs, k=len(pairs))) for _ in range(2000))
        summary["paired_score_95pct_bootstrap"] = [means[50], means[1949]]
    return summary


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("Stockfish/src/stockfish"))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-plies", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--book", type=Path, help="EPD opening book for evaluation only")
    parser.add_argument("--training-book", type=Path, help="EPD opening book for self-play only")
    match_options = parser.add_mutually_exclusive_group()
    match_options.add_argument("--match", nargs=2, type=Path, metavar=("NEW", "OPPONENT"),
                               help="Play a standalone match between two custom nets")
    match_options.add_argument("--match-stockfish", nargs=2, type=Path, metavar=("NET", "BINARY"),
                               help="Play a custom net against a separate stock binary")
    match_options.add_argument("--test-stockfish", type=Path, metavar="BINARY",
                               help="Test each trained checkpoint against Stockfish at 4000:400 nodes")
    parser.add_argument("--match-int8", action="store_true",
                        help="Use int8 for the first engine and FP32 for its opponent")
    parser.add_argument("--opponent-nodes", type=int,
                        help="Nodes per move for the official Stockfish opponent")
    parser.add_argument("--lr", type=float, help="Override the saved Adam learning rate for future rounds")
    args = parser.parse_args()
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0 or args.match or args.match_stockfish):
        parser.error("--lr requires a positive finite rate and a training run")
    if args.opponent_nodes is not None and (args.opponent_nodes < 1 or not args.match_stockfish):
        parser.error("--opponent-nodes requires a positive count and --match-stockfish")
    if args.training_book and (args.match or args.match_stockfish):
        parser.error("--training-book is only used for training")
    if args.match_int8 and (not args.match or any(path.suffix.lower() == ".nnue" for path in args.match)):
        parser.error("--match-int8 requires --match with two tiny evaluator checkpoints")
    if min(args.rounds, args.games, args.pairs, args.nodes, args.workers, args.max_plies) < 1:
        parser.error("Counts and limits must be positive")
    args.engine = args.engine.resolve(strict=True)
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items()
                if k not in {"rounds", "engine", "run", "book", "training_book", "match", "match_int8", "match_stockfish", "opponent_nodes", "test_stockfish", "lr"}}
    settings["engine"] = str(args.engine)
    loaded_books = {}
    for option in ("book", "training_book"):
        path = getattr(args, option)
        if path is None:
            continue
        path = path.resolve(strict=True)
        if path not in loaded_books:
            raw = path.read_bytes()
            loaded_books[path] = (hashlib.sha256(raw).hexdigest(), raw.splitlines())
            del raw
        digest, positions = loaded_books[path]
        settings[f"{option}_sha256"] = digest
        setattr(args, option, positions)
    if args.match:
        args.match = [weight.resolve(strict=True) for weight in args.match]
        settings["match"] = [
            {"path": str(weight), "sha256": hashlib.sha256(weight.read_bytes()).hexdigest()}
            for weight in args.match
        ]
    args.opponent_engine = None
    if args.match_stockfish:
        net, binary = (path.resolve(strict=True) for path in args.match_stockfish)
        if binary == args.engine:
            parser.error("--match-stockfish requires a separate opponent binary")
        args.opponent_engine = binary
        args.match = (net, None)
        settings["match_stockfish"] = {
            "weights": str(net),
            "weights_sha256": hashlib.sha256(net.read_bytes()).hexdigest(),
            "opponent_engine": str(binary),
            "opponent_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
            "int8": "STOCKFISH_RL_INT8" in os.environ,
            "full_refresh": "STOCKFISH_RL_FULL_REFRESH" in os.environ,
        }
    if args.test_stockfish:
        binary = args.test_stockfish.resolve(strict=True)
        if binary == args.engine:
            parser.error("--test-stockfish requires a separate opponent binary")
        args.opponent_engine = binary
        settings["test_stockfish"] = {
            "opponent_engine": str(binary),
            "opponent_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
            "nodes": STOCKFISH_TEST_NODES,
            "opponent_nodes": STOCKFISH_TEST_OPPONENT_NODES,
            "int8": "STOCKFISH_RL_INT8" in os.environ,
            "full_refresh": "STOCKFISH_RL_FULL_REFRESH" in os.environ,
        }
    if args.opponent_nodes is not None:
        settings["opponent_nodes"] = args.opponent_nodes
    if args.match_int8:
        settings["match_int8"] = True
    settings_path = args.run / "settings.json"
    previous_settings = json.loads(settings_path.read_text()) if settings_path.exists() else None
    if previous_settings is not None:
        prior_mode = {key: value for key, value in previous_settings.items() if key != "lr"}
        if settings != prior_mode:
            if not args.test_stockfish or {key: value for key, value in settings.items()
                                          if key != "test_stockfish"} != prior_mode:
                parser.error("Settings changed. Use a different --run directory.")
            print("Switching future checkpoint tests to Stockfish dev", flush=True)
        if args.lr is None:
            args.lr = previous_settings.get("lr")
        elif args.lr != previous_settings.get("lr", 0.001):
            print(f"Adam learning rate for future training rounds: {args.lr:g}", flush=True)
    if args.lr is not None:
        settings["lr"] = args.lr
    learning_rate = args.lr if args.lr is not None else 0.001
    atomic_json(settings_path, settings)

    if args.match:
        print(f"Playing {args.pairs} opening pairs", flush=True)
        records = games(args.run / "evaluation", args, *args.match,
                        2 * args.pairs, args.seed, paired=True)
        report = args.run / "report.json"
        atomic_json(report, match_summary(records))
        print(report.read_text(), end="")
        return

    import torch
    torch.set_num_threads(min(4, args.workers))
    torch.manual_seed(args.seed)
    net = model()

    def weights(round_number):
        return args.run / f"net-{round_number:03}.bin"

    if not weights(0).exists():
        export(net, weights(0))
    for number in range(1, args.rounds + 1):
        round_dir = args.run / f"round-{number:03}"
        report = round_dir / "report.json"
        if report.exists():
            print(report.read_text(), flush=True)
            continue
        print(f"Round {number}: generating {args.games} games", flush=True)
        started = time.monotonic()
        fresh = games(round_dir / "selfplay", args, weights(number - 1),
                      weights(number - 1), args.games, args.seed + number * 100000)
        print(f"Self-play stage: {time.monotonic() - started:.1f}s", flush=True)
        checkpoint = round_dir / "model.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(saved["state"])
            metrics = saved["metrics"]
        else:
            optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
            if number > 1:
                previous = args.run / f"round-{number - 1:03}" / "model.pt"
                previous_state = torch.load(previous, map_location="cpu", weights_only=True)
                net.load_state_dict(previous_state["state"])
                if "optimizer" in previous_state:
                    optimizer.load_state_dict(previous_state["optimizer"])
                    print("Restored Adam state from the previous round", flush=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            print(f"Adam learning rate: {learning_rate:g}", flush=True)
            replay = []
            if number > 1:
                previous_games = args.run / f"round-{number - 1:03}" / "selfplay"
                replay = [r for p in sorted(previous_games.glob("worker-*.jsonl"))
                          for r in read_records(p)]
            counts = {result: sum(r["result"] == result for r in fresh)
                      for result in ("1-0", "0-1", "1/2-1/2", "*")}
            print(f"Self-play outcomes: {counts}", flush=True)
            sample_count, loss = train(net, fresh + replay, args.seed + number, optimizer)
            metrics = dict(selfplay=counts, samples=sample_count, training_loss=loss,
                           learning_rate=learning_rate)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({
                "state": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "metrics": metrics,
            }, temporary)
            temporary.replace(checkpoint)
        export(net, weights(number))
        if args.test_stockfish:
            print(f"Round {number}: testing against Stockfish at 4000:400 nodes", flush=True)
            match = games(round_dir / "evaluation-stockfish", args, weights(number), None,
                          2 * args.pairs, args.seed + 800000000, paired=True)
            metrics["stockfish_match"] = {
                "nodes": STOCKFISH_TEST_NODES,
                "opponent_nodes": STOCKFISH_TEST_OPPONENT_NODES,
                **match_summary(match),
            }
            atomic_json(report, metrics)
            print(report.read_text(), flush=True)
            continue

        previous_round = number - 1
        print(f"Round {number}: testing against round {previous_round}", flush=True)
        match = games(round_dir / "evaluation-previous", args, weights(number),
                      weights(previous_round), 2 * args.pairs,
                      args.seed + 800000000 + number * 100000, paired=True)
        result = match_summary(match)
        metrics["fixed_node_match"] = {"opponent_round": previous_round, **result}

        prior = {}
        if previous_round:
            prior_report = args.run / f"round-{previous_round:03}" / "report.json"
            prior = json.loads(prior_report.read_text()).get("elo_progress", {})
        total = prior.get("cumulative_elo", 0.0)
        delta = result.get("elo")
        metrics["elo_progress"] = {
            "reference_round": prior.get("reference_round", previous_round),
            "delta_elo": delta,
            "cumulative_elo": total + delta if total is not None and delta is not None else None,
        }

        if number % 10 == 0:
            anchor_round = number - 10
            print(f"Round {number}: testing against anchor round {anchor_round}", flush=True)
            anchor = games(round_dir / "evaluation-anchor", args, weights(number),
                           weights(anchor_round), 10 * args.pairs,
                           args.seed + 1600000000 + number * 100000, paired=True)
            metrics["anchor_match"] = {"opponent_round": anchor_round, **match_summary(anchor)}
        atomic_json(report, metrics)
        print(report.read_text(), flush=True)


if __name__ == "__main__":
    main()

