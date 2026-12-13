"""Check UCI backend switches and time actual Prob search at equal NN budgets."""
import argparse
from bench import Engine, test, positions

parser = argparse.ArgumentParser()
parser.add_argument("--evals", type=int, default=25000, help="per position")
parser.add_argument("--require-512", action="store_true")
args = parser.parse_args()
if args.evals <= 0:
    parser.error("--evals must be positive")

e = Engine()
try:
    def select(mode):
        lines = e.command(f"setoption name Backend value {mode}\nisready", "readyok")
        msg = next(x for x in lines if x.startswith("info string backend "))
        print(msg, flush=True)
        assert msg.split()[3] == mode
        if args.require_512 and mode != "FP32" and not msg.endswith(" VNNI512"):
            raise RuntimeError("Expected a native VNNI512 engine")

    def policy():
        return e.command("position startpos\npolicy", "policyok")

    original = policy()
    results = {}
    for mode in ("FP32", "Dense8", "Tower8"):
        select(mode)
        output = policy()
        assert (output == original) == (mode == "FP32")
        test(e)
        e.mode("Prob")
        total = elapsed = nodes = 0
        for pos in positions:
            move, stats, _ = e.search(pos, f"evals {args.evals}")
            assert move != "0000" and 0 < stats["evals"] <= args.evals
            total += stats["evals"]
            elapsed += stats["us"]
            nodes += stats["nodes"]
        results[mode] = total * 1e6 / elapsed
        print(f"{mode}: {results[mode]:,.0f} NN evals/s, {nodes*1e6/elapsed:,.0f} NPS, "
              f"{results[mode]/results['FP32']:.2f}x FP32", flush=True)
    select("FP32")
    assert policy() == original
finally:
    e.close()
