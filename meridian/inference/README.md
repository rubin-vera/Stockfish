# Tiny Gyal 8 standalone inference

Run from the repo root with Python 3, NumPy, GCC with C++20 and AVX2/FMA hardware. Use a local copy of tinygyal-8.pb.gz (SHA-256 b6b55cb12f653f7321b79adfa5c87067762f23284f7799858b5db855add961a2). The script only imports the protobuf decoding helpers in convert.py. No chess engine is built or run.

```sh
python meridian/inference/run.py /path/to/tinygyal-8.pb.gz 0.75 3
```

The optional last two arguments specify seconds per trial and repetition count. Use an odd count. Each worker cycles through 64 pre-encoded positions from different short games, eight history boards per position, with repetition planes zeroed. No inference cache. Timing starts after warmup and excludes weight packing, compilation, feature encoding, legal move generation, output verification and thread launch. Throughput is aggregate positions per second. Each thread processes its own batches. The dense value projection shares weights across batch members, while convolutions run per board.

- both computes the residual tower, scalar tanh value and all 80 x 64 raw policy outputs.
- legal computes the same value and only the final convolution outputs for supplied legal moves. It retains the policy tower. Neither variant includes softmax.
- value skips policy entirely.

Each batch size and head combination is checked against a NumPy float64 reference across all 64 boards before measurement. The checks reject non-finite outputs and any absolute error above 0.0001. All native weights and activations remain FP32 after unpacking and folding batch normalization. Neither chess search nor an inference cache participates in these results.

## Optimizations

* The input encoder lists set piece-square features and stores the spatially constant features separately. Inside the timer, the first convolution scatters each active feature into a padded board and adds constant-plane contributions using nine edge and corner patterns.
* Winograd F(2x2,3x3) replaces 36 spatial multiplications per four output squares and channel pair with 16 transformed products plus additions. Filter transforms are prepared once. This applies to the residual blocks, policy convolution and full output head. The legal-only output still uses individual direct dot products.
* An AVX2 mask identifies nonzero ReLU outputs eight at a time. Only those rows contribute to the 2048 by 128 value projection. An extra cache line separates input strides between batch members.

For ablations, set any combination of environment variables DENSE_INPUT=1, DIRECT=1 and SCALAR_SKIP=1 to switch back to the earlier input, convolution or zero-skipping method respectively. For the exact historical baseline use the earlier commit below.

## Measurements

Windows x64, GCC 16.2, Core i5-6400. Each line shows the median throughput across three trials and the individual extremes. Compare like batch sizes, especially batch 1 for latency. Batch counts are per worker. Throughput estimates from short desktop trials fluctuate with system load. The checksum depends on how many queries finished.

### Optimized, 0.75 seconds per trial

```
Mean legal moves 33.765625
both threads 1 batch 1 positions/s 20343 min 20336 max 22937 maxerr 8.58307e-06 checksum -8697.87
both threads 1 batch 8 positions/s 24146 min 19091 max 24641 maxerr 8.58307e-06 checksum -9869.84
both threads 1 batch 32 positions/s 24872 min 22753 max 25995 maxerr 8.58307e-06 checksum -10498.7
legal threads 1 batch 1 positions/s 27685 min 22858 max 31886 maxerr 6.19888e-06 checksum 56969.4
legal threads 1 batch 4 positions/s 35149 min 31951 max 35508 maxerr 6.19888e-06 checksum 70912.7
legal threads 1 batch 8 positions/s 33195 min 32907 max 36726 maxerr 6.19888e-06 checksum 71089.5
legal threads 1 batch 16 positions/s 37139 min 34255 max 37872 maxerr 6.19888e-06 checksum 75510
legal threads 1 batch 32 positions/s 33850 min 33720 max 37791 maxerr 6.19888e-06 checksum 72824.2
legal threads 1 batch 64 positions/s 32838 min 27666 max 33473 maxerr 6.19888e-06 checksum 65010.7
value threads 1 batch 1 positions/s 37854 min 36892 max 38374 maxerr 3.03984e-06 checksum -1793.26
value threads 1 batch 8 positions/s 38891 min 38607 max 42451 maxerr 3.03984e-06 checksum -1899.91
value threads 1 batch 32 positions/s 41014 min 40414 max 41884 maxerr 3.03984e-06 checksum -1955.76
both threads 4 batch 1 positions/s 74428 min 62989 max 76559 maxerr 8.58307e-06 checksum -31929.3
both threads 4 batch 8 positions/s 84775 min 84332 max 87765 maxerr 8.58307e-06 checksum -36387.1
both threads 4 batch 32 positions/s 89390 min 89333 max 92428 maxerr 8.58307e-06 checksum -39885.7
legal threads 4 batch 1 positions/s 112737 min 111473 max 116074 maxerr 6.19888e-06 checksum 235361
legal threads 4 batch 4 positions/s 124815 min 113377 max 127830 maxerr 6.19888e-06 checksum 253199
legal threads 4 batch 8 positions/s 132509 min 125397 max 134753 maxerr 6.19888e-06 checksum 271594
legal threads 4 batch 16 positions/s 132714 min 131594 max 135798 maxerr 6.19888e-06 checksum 276686
legal threads 4 batch 32 positions/s 115013 min 92534 max 117312 maxerr 6.19888e-06 checksum 224748
legal threads 4 batch 64 positions/s 124118 min 123660 max 132036 maxerr 6.19888e-06 checksum 262872
value threads 4 batch 1 positions/s 135245 min 134322 max 137856 maxerr 3.03984e-06 checksum -6460.65
value threads 4 batch 8 positions/s 151172 min 145991 max 154622 maxerr 3.03984e-06 checksum -7161.17
value threads 4 batch 32 positions/s 152330 min 151196 max 162277 maxerr 3.03984e-06 checksum -7383.54
```

### Baseline at 6d175965, 0.65 seconds per trial

```
Mean legal moves 33.765625
max error value 4.09037e-06 policy 1.04904e-05
both threads 1 batch 1 positions/s 14727 min 14662 max 14741 checksum -5033.05
both threads 1 batch 4 positions/s 14919 min 14807 max 15014 checksum -5103.97
both threads 1 batch 8 positions/s 15341 min 15026 max 15346 checksum -5167.53
both threads 1 batch 16 positions/s 15234 min 15074 max 15273 checksum -5168.28
legal threads 1 batch 1 positions/s 20512 min 20000 max 20903 checksum 36819.9
legal threads 1 batch 8 positions/s 21716 min 21587 max 22038 checksum 39169.5
value threads 1 batch 1 positions/s 23349 min 23265 max 23438 checksum -961.081
both threads 4 batch 1 positions/s 55048 min 54993 max 55508 checksum -21960.8
both threads 4 batch 4 positions/s 55867 min 55697 max 56232 checksum -21669.1
both threads 4 batch 8 positions/s 58172 min 57020 max 58404 checksum -21162.8
both threads 4 batch 16 positions/s 57816 min 56567 max 57888 checksum -21353.9
legal threads 4 batch 1 positions/s 76413 min 75932 max 77749 checksum 138091
legal threads 4 batch 8 positions/s 80282 min 79765 max 82715 checksum 145662
value threads 4 batch 1 positions/s 86900 min 86423 max 87063 checksum -3577.93
```
