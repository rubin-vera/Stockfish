"""Adapt pinned HalfKA trainer and Stockfish 17.1 for CPU 128/16/16 training."""
from pathlib import Path
import sys


def edit(path, old, new):
    text = path.read_text()
    if old not in text:
        raise RuntimeError(f"Pinned source mismatch in {path}: {old[:80]}")
    path.write_text(text.replace(old, new))


trainer, engine = map(Path, sys.argv[1:])
edit(trainer / "model.py", "import ranger", "")
edit(trainer / "model.py", "import pytorch_lightning as pl", "")
edit(trainer / "model.py", "class NNUE(pl.LightningModule):", "class NNUE(nn.Module):")
for old, new in (("L1 = 3072", "L1 = 128"), ("L2 = 15", "L2 = 16"), ("L3 = 32", "L3 = 16")):
    edit(trainer / "model.py", old, new)
# CPU tensors own their buffers after the C++ batch is released.
edit(trainer / "nnue_dataset.py", ".pin_memory().to(device=device, non_blocking=True)", ".to(device=device).clone()")
edit(trainer / "serialize.py", "import pytorch_lightning as pl", "")
edit(trainer / "serialize.py", "from numba import njit", "")
edit(trainer / "serialize.py", "@njit\n", "")
(trainer / "feature_transformer.py").write_text('''import math
import torch
from torch import nn
from torch.nn import functional as F


class DoubleFeatureTransformerSlice(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        sigma = math.sqrt(1 / num_inputs)
        self.weight = nn.Parameter(torch.empty(num_inputs, num_outputs).uniform_(-sigma, sigma))
        self.bias = nn.Parameter(torch.empty(num_outputs).uniform_(-sigma, sigma))

    def accumulate(self, indices, values):
        mask = indices >= 0
        indices = indices.clamp_min(0).long()
        return F.embedding_bag(indices, self.weight, mode="sum",
                               per_sample_weights=values * mask) + self.bias

    def forward(self, white_indices, white_values, black_indices, black_values):
        return (self.accumulate(white_indices, white_values),
                self.accumulate(black_indices, black_values))
''')
arch = engine / "src/nnue/nnue_architecture.h"
for old, new in (("TransformedFeatureDimensionsBig = 3072", "TransformedFeatureDimensionsBig = 128"),
                 ("L2Big                           = 15", "L2Big                           = 16"),
                 ("L3Big                           = 32", "L3Big                           = 16")):
    edit(arch, old, new)
edit(arch, "Layers::AffineTransformSparseInput<TransformedFeatureDimensions, FC_0_OUTPUTS + 1>",
     "Layers::AffineTransform<TransformedFeatureDimensions, FC_0_OUTPUTS + 1>")
affine = engine / "src/nnue/layers/affine_transform.h"
edit(affine, "if constexpr (OutputDimensions > 1)",
     "if constexpr (OutputDimensions > 1 && OutputDimensions % 16 == 0)")
edit(affine, "#else\n        // Use old implementation for the other architectures.",
     '''        else
        {
            for (IndexType row = 0; row < OutputDimensions; ++row)
            {
                OutputType sum = biases[row];
                for (IndexType col = 0; col < InputDimensions; ++col)
                    sum += input[col] * weights[get_weight_index(row * PaddedInputDimensions + col)];
                output[row] = sum;
            }
        }
#else
        // Use old implementation for the other architectures.''')
edit(engine / "src/evaluate.cpp", "bool smallNet           = use_smallnet(pos);", "bool smallNet           = false;")
edit(engine / "src/evaluate.cpp", "    ss << '\\n' << NNUE::trace(pos, networks, *caches) << '\\n';", "")
edit(engine / "src/evaluate.cpp", "    Value v                 = psqt + positional;",
     '    Value v                 = psqt + positional;\n    ss << "HalfKA raw evaluation " << v << "\\n";')
edit(engine / "src/engine.cpp", '    networks->small.verify(options["EvalFileSmall"], onVerifyNetworks);', "")
print("Prepared HalfKAv2_hm 128/16/16 with 8 stacks")
