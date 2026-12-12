# Tiny Gyal 8 AVX2 quantization experiment

Use GCC with C++20, Python with NumPy, and an x86-64 CPU with AVX2 and FMA. Run from the branch root with the same Tiny Gyal weights as the [FP32 benchmark](README.md).

```sh
python meridian/inference/run.py /path/to/tinygyal-8.pb.gz 0.65 3 --int8
```

The last three arguments specify seconds per trial, trial count and the experiment flag. Omit the flag for the standard FP32 suite. No quantized weights are saved. The executable holds alternate layouts for comparisons, so its total RAM usage is not representative of a deployed model.

## Paths

| Mode | Computation |
|---|---|
| fp32 | Existing FP32 sparse input, Winograd and sparse value projection |
| w8a32 | Store the 2048 by 128 value matrix as signed bytes, convert to FP32 in the sparse multiply |
| dense8 | Use integer dot products for that matrix, keeping the original FP32 policy path |
| policy8 | dense8 plus INT8 for the intermediate policy convolution |
| tower8 | policy8 plus INT8 for the four 3x3 residual convolutions |

These are mixed precision experiments. The first convolution, squeeze-and-excitation, nonlinearities, residual additions, final legal-move logits, 1x1 value convolution and scalar readout stay in FP32. The last two modes use direct integer convolutions in place of selected Winograd layers. The policy8 value-only path is identical to dense8 and is timed just once.

Weights have symmetric scales per output channel. The 262,144-weight projection occupies 256 KiB of packed weights instead of 1 MiB, plus 512 bytes for scales. Each activation tensor is dynamically scaled per board after ReLU. We limit unsigned input bytes to 0 through 127 and signed weights to -127 through 127. This prevents saturation in AVX2 pair sums before accumulation into 32-bit integers. All activation conversion and rescaling is timed.

## Checks and interpretation

A scalar check exercises the packed projection and five convolution kernels on deterministic integer inputs before timing. The NumPy FP64 reference measures approximation error over 64 boards. The first block reports mean and maximum absolute tanh value error on [-1,1], mean absolute legal logit error and the count of matching top legal moves. The timing lines give aggregate positions per second across independent workers, with batch size per worker. The maxerr field combines the largest absolute discrepancy among all outputs requested in that test. The FP32 path enforces 0.0001 tolerance. Quantized paths reject non-finite outputs and report the magnitude of changes. No data-dependent calibration, training, or engine matches were used.

Timings exclude weight conversion, input encoding, legal move generation, search and softmax. All runs use the same 64 pre-encoded boards. Short runs on a shared desktop are sensitive to other processes. Top-move agreement alone cannot establish playing strength.

## Core i5-6400, Windows, GCC 16.2

Median of three trials with min and max. Each trial runs at least 0.65 seconds after warmup. No AVX-512 VNNI was available.

```
Mean legal moves 33.765625
fp32 value_mae 4.9243e-07 value_max 3.03984e-06 legal_logit_mae 8.09001e-07 top1 64/64
w8a32 value_mae 0.00118136 value_max 0.0036993 legal_logit_mae 8.09001e-07 top1 64/64
dense8 value_mae 0.0017823 value_max 0.00802936 legal_logit_mae 8.09001e-07 top1 64/64
policy8 value_mae 0.0017823 value_max 0.00802936 legal_logit_mae 0.0266238 top1 63/64
tower8 value_mae 0.0240552 value_max 0.120528 legal_logit_mae 0.100228 top1 60/64
fp32 legal threads 1 batch 1 positions/s 29522 min 29118 max 33025 maxerr 6.19888e-06 checksum 54906.5
fp32 legal threads 1 batch 8 positions/s 31610 min 30513 max 34426 maxerr 6.19888e-06 checksum 57853.5
fp32 value threads 1 batch 1 positions/s 34831 min 34679 max 38176 maxerr 3.03984e-06 checksum -1479.47
w8a32 legal threads 1 batch 1 positions/s 31609 min 29333 max 31973 maxerr 0.0036993 checksum 55652.2
w8a32 legal threads 1 batch 8 positions/s 31286 min 31174 max 34669 maxerr 0.0036993 checksum 58185.7
w8a32 value threads 1 batch 1 positions/s 34329 min 29751 max 37159 maxerr 0.0036993 checksum -1412.38
dense8 legal threads 1 batch 1 positions/s 33673 min 27889 max 36913 maxerr 0.00802936 checksum 58944.8
dense8 legal threads 1 batch 8 positions/s 33783 min 33511 max 35328 maxerr 0.00802936 checksum 61452.6
dense8 value threads 1 batch 1 positions/s 40430 min 39555 max 44092 maxerr 0.00802936 checksum -1741.49
policy8 legal threads 1 batch 1 positions/s 34702 min 32225 max 37679 maxerr 0.179947 checksum 62829.9
policy8 legal threads 1 batch 8 positions/s 39546 min 36479 max 40111 maxerr 0.179947 checksum 69744.4
tower8 legal threads 1 batch 1 positions/s 40576 min 39735 max 40775 maxerr 0.515192 checksum 77963.6
tower8 legal threads 1 batch 8 positions/s 41767 min 41007 max 41966 maxerr 0.515192 checksum 80278.5
tower8 value threads 1 batch 1 positions/s 47386 min 47190 max 47611 maxerr 0.120528 checksum 9.38991
tower8 legal threads 4 batch 1 positions/s 149955 min 149805 max 151099 maxerr 0.515192 checksum 290369
tower8 legal threads 4 batch 8 positions/s 156658 min 155593 max 157539 maxerr 0.515192 checksum 302457
tower8 value threads 4 batch 1 positions/s 176527 min 176200 max 177618 maxerr 0.120528 checksum 36.2124
policy8 legal threads 4 batch 1 positions/s 129900 min 129496 max 135821 maxerr 0.179947 checksum 237516
policy8 legal threads 4 batch 8 positions/s 138438 min 137618 max 140149 maxerr 0.179947 checksum 250158
dense8 legal threads 4 batch 1 positions/s 127488 min 123523 max 135026 maxerr 0.00802936 checksum 231263
dense8 legal threads 4 batch 8 positions/s 110008 min 97026 max 118819 maxerr 0.00802936 checksum 195476
dense8 value threads 4 batch 1 positions/s 148245 min 143666 max 149944 maxerr 0.00802936 checksum -6197.52
w8a32 legal threads 4 batch 1 positions/s 111189 min 110991 max 111459 maxerr 0.0036993 checksum 199993
w8a32 legal threads 4 batch 8 positions/s 120021 min 117956 max 125825 maxerr 0.0036993 checksum 218100
w8a32 value threads 4 batch 1 positions/s 128585 min 126008 max 132775 maxerr 0.0036993 checksum -5411.19
fp32 legal threads 4 batch 1 positions/s 115243 min 108307 max 119088 maxerr 6.19888e-06 checksum 205471
fp32 legal threads 4 batch 8 positions/s 127734 min 125666 max 128936 maxerr 6.19888e-06 checksum 229241
fp32 value threads 4 batch 1 positions/s 135591 min 134752 max 140007 maxerr 3.03984e-06 checksum -5640.64
```
