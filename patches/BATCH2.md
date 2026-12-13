# Batch 2 – standalone speed trials

Run in an initialized speed-lab clone on the EPYC VM. All 50 patches are based directly on official Stockfish c256bd0873f1ab708fc8b88eea32d3818c431ff4. Use batch2.py for these trials. The older runners can stack commits.

    python3 batch2.py --check
    python3 -u batch2.py 2>&1 | tee batch2.log
    grep '^RESULT ' batch2.log

To resume at 45, run python3 batch2.py {45..70}. To repeat a promising candidate without screening, run python3 batch2.py --confirm 45. Each invocation gets a new results folder. The checker tests patch application only. No speed baseline is moved.

The runner builds dev once and tests one candidate at a time. It pins 16 concurrent engine pairs to guest CPUs 0–31 at depth 15. Each phase excludes two warmup waves. The 64-pair screen requires more than 0.5% and positive median. Qualifiers get 256 new pairs, using the existing parallel.py confirmation rules. The confidence bounds are approximate and per trial. Treat winners as leads and replicate separately, especially after many comparisons. A 2% gain is a target, not a prediction.

Both default and depth-specific node counts are checked. A failed build or changed signature is logged as ERROR and excluded. Matching nodes cannot establish full functional equivalence. Unchanged machine code is possible. Timings depend on the architecture, compiler, and full-load environment. The GCC flags are intended for the native Linux build, not universal binaries.

Results live under .git/speed-lab/batch2/<run>/results.jsonl with per-trial measurements alongside. Candidate refs are local under refs/speed-trials/batch2/<run>/<number>. Nothing is pushed automatically.

## NNUE kernels and memory layout

- [21](./21.patch) Stripe sparse VNNI dot products across 4 independent chains
- [22](./22.patch) Stripe sparse VNNI dot products across 6 independent chains
- [23](./23.patch) Stripe sparse VNNI dot products across 8 independent chains
- [24](./24.patch) Pipeline sparse column cache requests twelve indices ahead
- [25](./25.patch) Build sparse index masks with parallel bit deposits
- [26](./26.patch) Use native word compression stores for sparse indices
- [27](./27.patch) Use unsigned low products and explicit shift in feature activation
- [28](./28.patch) Stage transformer stores before a separate sparse index pass
- [29](./29.patch) Shrink accumulator working tile to eight ZMM registers
- [30](./30.patch) Stream weights in reverse tile order on incremental updates
- [31](./31.patch) Replace single-row sign shifts with byte compare and interleave
- [32](./32.patch) Subtract odd NNUE rows by two independent widening passes
- [33](./33.patch) Process threats separately from PSQ rows in the incremental kernel
- [34](./34.patch) Collapse four PSQ dispatch variants into one dynamic tile loop
- [35](./35.patch) Evaluate the black accumulator first in dual updates
- [36](./36.patch) Split joint perspective updates into independent forward passes
- [37](./37.patch) Interleave dirty metadata before the aligned accumulator body
- [38](./38.patch) Skew adjacent accumulator frames by three cache lines
- [39](./39.patch) Pad refresh-cache entries to break power-of-two set conflicts
- [40](./40.patch) Preload the dense network head during sparse propagation

## Threats, position updates and move encoding

- [41](./41.patch) Bypass dirty threat expansion for empty and singleton masks
- [42](./42.patch) Compress board bytes alongside threat square indices
- [43](./43.patch) Eliminate overlapping full-width dirty-list writes
- [44](./44.patch) Reorder pawn-pair deltas next to moved-piece metadata
- [45](./45.patch) Fuse normal capture undo into a direct board and bitboard restore
- [46](./46.patch) Use one AVX2 board load pair for packed repetition snapshots
- [47](./47.patch) Reuse parent packed placement for quiet moves instead of reading board
- [48](./48.patch) Compute checkers from own attackers only on checking moves
- [49](./49.patch) Eagerly populate threat maps while slider data is hot
- [50](./50.patch) Use arithmetic pawn move encoding after AVX512 compression

## Move generation, sorting and search

- [51](./51.patch) Route sparse destination sets around AVX512 byte compression
- [52](./52.patch) Use narrow stores for ordinary slider and leaper move lists
- [53](./53.patch) Generate singleton king captures by reverse attack query
- [54](./54.patch) Sort short capture lists by stable rank scatter
- [55](./55.patch) Partition quiet moves with scalar stable insertion only
- [56](./56.patch) Isolate recursive move buffers from picker metadata
- [57](./57.patch) Move the TT probe ahead of shared correction loads
- [58](./58.patch) Remove speculative history traffic on all child nodes
- [59](./59.patch) Replace approximate TT prefetch with exact child key at handoff
- [60](./60.patch) Separate recursive search frames onto cache line boundaries

## GCC build experiments

- [61](./61.patch) Tune instruction costs for the host CPU
- [62](./62.patch) Prefer 256-bit auto-vectorization alongside explicit ZMM kernels
- [63](./63.patch) Favor wide auto-vectorization throughout the engine
- [64](./64.patch) Trade automatic loop duplication for instruction cache capacity
- [65](./65.patch) Minimize hot code footprint with size optimization
- [66](./66.patch) Raise inlining budget across translation units
- [67](./67.patch) Restrict cloning and automatic inlining to shrink the search tree code
- [68](./68.patch) Place hot loops and functions on 64-byte fetch boundaries
- [69](./69.patch) Enable speculative scheduling before register allocation
- [70](./70.patch) Use one GCC LTO partition for all hot paths
