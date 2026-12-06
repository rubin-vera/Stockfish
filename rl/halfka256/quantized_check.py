"""Integer reference for the AVX2 HalfKAv2_hm 256/16/16 exported network."""
import torch
import argparse
from pathlib import Path
import re
import subprocess


def trunc_div(value, divisor):
    return torch.div(value, divisor, rounding_mode="trunc")


def quantized_scores(path, fens):
    import features
    import nnue_dataset
    from serialize import NNUEReader

    # Read the exported bytes using real features, without training factorization.
    feature_set = features.get_feature_set_from_name("HalfKAv2_hm")
    with torch.random.fork_rng(devices=[]), path.open("rb") as source:
        net = NNUEReader(source, feature_set).model
    width = net.input.weight.shape[1] - net.num_psqt_buckets
    half = width // 2
    weight = (net.input.weight.detach()[:, :width] * 127).round().to(torch.int64)
    bias = (net.input.bias.detach()[:width] * 127).round().to(torch.int64)
    psqt_weight = (net.input.weight.detach()[:, width:] * 9600).round().to(torch.int64)
    layers = []
    for first, second, final in net.layer_stacks.get_coalesced_layer_stacks():
        layers.append([
            ((layer.weight.detach() * scale).round().to(torch.int64),
             (layer.bias.detach() * bias_scale).round().to(torch.int64))
            for layer, scale, bias_scale in ((first, 64, 8128), (second, 64, 8128),
                                              (final, 9600 / 127, 9600))
        ])
    predictions = []
    for fen in fens:
        raw = nnue_dataset.make_sparse_batch_from_fens(feature_set, [fen], [0], [0], [0])
        try:
            us, them, wi, wv, bi, bv, result, score, psqt, stacks = raw.contents.get_tensors("cpu")
        finally:
            nnue_dataset.destroy_sparse_batch(raw)
        perspectives = []
        psqts = []
        for indices, values in ((wi, wv), (bi, bv)):
            valid = indices[0] >= 0
            indices = indices[0, valid].long()
            values = values[0, valid].to(torch.int64)
            accumulated = bias + (weight[indices] * values[:, None]).sum(0)
            # The engine doubles the FT weights and accumulates in signed int16.
            accumulated = (2 * accumulated + 32768).remainder(65536) - 32768
            accumulated = accumulated.clamp(0, 254)
            perspectives.append(accumulated[:half] * accumulated[half:] // 512)
            psqts.append((psqt_weight[indices] * values[:, None]).sum(0))
        if not bool(us.item()):
            perspectives.reverse()
            psqts.reverse()
        transformed = torch.cat(perspectives)
        bucket = int(stacks.item())
        (w0, b0), (w1, b1), (w2, b2) = layers[bucket]
        first = w0 @ transformed + b0
        # SSE2 square activation saturates its inputs to int16 before squaring.
        square = (first[:16].clamp(-32768, 32767).square() >> 19).clamp(0, 127)
        linear = (first[:16] >> 6).clamp(0, 127)
        second = ((w1 @ torch.cat((square, linear)) + b1) >> 6).clamp(0, 127)
        positional = (w2 @ second + b2)[0] + trunc_div(first[16] * 9600, 127 * 64)
        psqt_value = trunc_div(psqts[0][int(psqt.item())] - psqts[1][int(psqt.item())], 2)
        predictions.append(int(trunc_div(positional, 16) + trunc_div(psqt_value, 16)))
    return predictions


def main():
    import chess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    args.net = args.net.resolve(strict=True)
    args.engine = args.engine.resolve(strict=True)
    board = chess.Board()
    fens = [board.fen()]
    for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
        board.push_uci(move)
        fens.append(board.fen())
    fens.extend(["8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",
                 "8/8/8/4k3/8/4K3/4P3/8 b - - 0 1",
                 "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"])
    reference = quantized_scores(args.net, fens)
    maximum = 0
    for fen, expected in zip(fens, reference):
        commands = f"setoption name EvalFile value {args.net}\nposition fen {fen}\neval\nquit\n"
        result = subprocess.run([args.engine], input=commands, text=True, capture_output=True,
                                timeout=60, check=True)
        match = re.search(r"HalfKA raw evaluation\s+([+-]?\d+)", result.stdout)
        if not match:
            raise RuntimeError(result.stdout + result.stderr)
        actual = int(match.group(1))
        error = abs(expected - actual)
        maximum = max(maximum, error)
        print(f"Reference {expected}, engine {actual}, difference {error}", flush=True)
    if maximum > 1:
        raise RuntimeError(f"Quantized reference/engine mismatch {maximum}")
    print(f"Quantized verification passed on {len(fens)} positions. Max error {maximum}.", flush=True)


if __name__ == "__main__":
    main()
