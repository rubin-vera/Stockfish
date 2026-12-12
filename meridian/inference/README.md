# Tiny Gyal 8 standalone inference

Run from the repo root with Python 3, NumPy, GCC with C++20 and AVX2/FMA hardware. Use a local copy of tinygyal-8.pb.gz (SHA-256 b6b55cb12f653f7321b79adfa5c87067762f23284f7799858b5db855add961a2). The script only imports the protobuf decoding helpers in convert.py. No chess engine is built or run.

```sh
python meridian/inference/run.py /path/to/tinygyal-8.pb.gz 1 3
```

The optional last two arguments specify seconds per trial and repetition count. Use an odd count. Each worker cycles through 64 pre-encoded positions from different short games, eight history boards per position, with repetition planes zeroed. No inference cache. Timing starts after warmup and excludes weight packing, compilation, feature encoding, legal move generation, output verification and thread launch. Throughput is aggregate positions per second. Each thread processes its own batches. The dense value projection shares weights across batch members, while convolutions run per board.

- both computes the residual tower, scalar tanh value and all 80 x 64 raw policy outputs.
- legal computes the same value and only the final convolution outputs for supplied legal moves. It retains the policy tower. Neither variant includes softmax.
- value skips policy entirely.

Native FP32 results are compared against NumPy float64 on eight boards, including all 5,120 policy outputs and the legal subset. Batch normalization is folded for native execution. The benchmark is specialized for this exact network. This measures inference capacity, not playing strength or search speed.

## Intel i5-6400, Windows x64, GCC 16.2

Median of three one-second trials per configuration. Min/max are trial throughputs. The checksum depends on the number of positions completed.

```
Mean legal moves 33.765625
max error value 4.09037e-06 policy 1.04904e-05
both threads 1 batch 1 positions/s 13920 min 13796 max 14655 checksum -7940.71
both threads 1 batch 4 positions/s 13799 min 13770 max 14742 checksum -7928.48
both threads 1 batch 8 positions/s 14089 min 12478 max 14804 checksum -7857.92
both threads 1 batch 16 positions/s 14289 min 14184 max 15217 checksum -7878.87
legal threads 1 batch 1 positions/s 17745 min 14828 max 20652 checksum 49071.4
legal threads 1 batch 8 positions/s 19877 min 19324 max 20850 checksum 55344.6
value threads 1 batch 1 positions/s 21750 min 21393 max 22910 checksum -1395.65
both threads 4 batch 1 positions/s 53445 min 52296 max 55079 checksum -33834.2
both threads 4 batch 4 positions/s 56719 min 55907 max 56972 checksum -32600.9
both threads 4 batch 8 positions/s 57437 min 57411 max 58616 checksum -32204
both threads 4 batch 16 positions/s 56589 min 56418 max 57777 checksum -32592.5
legal threads 4 batch 1 positions/s 76948 min 76292 max 77260 checksum 212600
legal threads 4 batch 8 positions/s 79941 min 76559 max 80966 checksum 219024
value threads 4 batch 1 positions/s 85251 min 84217 max 85470 checksum -5387.11
```
