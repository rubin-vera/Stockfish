# Speed trials 01–20

These are hypotheses for c256bd0873f1ab708fc8b88eea32d3818c431ff4. Each file is a standalone unified diff. No search constants, evaluation weights or intended move ordering changes.

Run from the initialized speed-lab checkout on the VM.

    python3 trials.py --check
    python3 trials.py 1
    python3 trials.py {2..20} 2>&1 | tee trials-02-20.log

With no numbers the runner tries all 20 in order. Use explicit numbers to resume after an interruption. Already accepted trials are skipped in this batch. Rejected trials run again if explicitly included. Use --check before starting the batch as it checks all specified patches against the current baseline. Omit already accepted numbers when checking again.

Each trial uses a temporary Git index to build a single candidate commit on the current speed-baseline. Candidate refs are local under refs/speed-trials/<number>/<base>. The existing speed.py runner controls measurements and promotion. A normal rejection continues the series. A conflict, build failure, signature mismatch or measurement error stops it. Inspect the output and resume with the remaining numbers. No automatic pushes.

A default bench match alone cannot prove equivalence. Keep other workloads off the VM. The runner retains the existing point-estimate gate. With 20 trials, recheck apparent winners independently before claiming gains.

## Candidates

1. Accumulate slider pins locally and publish once (`position.cpp`)
2. Use stable sorting networks for two to four first-stage moves (`movepick.cpp`)
3. Overlap black PSQ row fetches with white accumulation (`nnue/nnue_accumulator.cpp`)
4. Select TT victim by parallel pairwise comparisons (`tt.cpp`)
5. Bypass the prior state load for short repetition windows (`position.cpp`)
6. Shift packed board to offset 256 and use a 288-byte state stride (`position.h`)
7. Fold the SEE pin filter into the attacker availability test (`position.cpp`)
8. Skip unreachable capture generators using empty-board rays (`movegen.cpp`)
9. Specialize low-ply history division by ply (`movepick.cpp`)
10. Expand continuation updates into fixed stack offsets (`search.cpp`)
11. Reduce threats in a balanced tree with direct king lookup (`position.cpp`)
12. Pack board nibbles with independent byte arithmetic (`position.cpp`)
13. Suppress SEE x-ray queries without surviving compatible sliders (`position.cpp`)
14. Warm distant continuation entries in a separate quiet move pass (`movepick.cpp`)
15. Request ownership of the next state before copying the current state (`position.cpp`)
16. Intersect pinned rays with destinations before slider lookup (`movegen.cpp`)
17. Decode packed TT hits with priority masks instead of trailing-zero count (`tt.cpp`)
18. Peel single-row NNUE updates before paired loop setup (`nnue/nnue_accumulator.cpp`)
19. Skip SIMD partition and sort for quiet lists below the cutoff (`movepick.cpp`)
20. Probe two repetition distances per iteration in chronological priority (`position.cpp`)
