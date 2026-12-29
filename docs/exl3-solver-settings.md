<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# EXL3 solver settings

EXL3's damping, seed and scale-search range were fixed in the code. They are now
settings, for the whole model or for matching modules. `BestOf` can also try several
settings for each module and keep the best. The defaults are the former constants, so
a config that names none of these quantizes as before.

## Settings

```python
from dataclasses import replace

from gptqmodel import EXL3Config, GoldenSectionScaleSolverConfig, LDLQSolverConfig, RecipeMix, T

base = EXL3Config(
    bits=4,
    codebook="mcg",
    solver=LDLQSolverConfig(damping=0.05),
    scale_solver=GoldenSectionScaleSolverConfig(low=0.2, high=1.6),
)
mix = RecipeMix(base).override(
    T.mlp().proj("down"),
    replace(base, solver=LDLQSolverConfig.grid(damping=(0.01, 0.025, 0.1))),
)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `LDLQSolverConfig.damping` | 0.025 | Amount added to the Hessian diagonal, as a fraction of its mean. Higher values trust a small calibration set less |
| `LDLQSolverConfig.seed` | 787 | Selects the random signs applied to rows and columns |
| `GoldenSectionScaleSolverConfig.low`, `high` | 0.1, 1.9 | Range searched for the global scale |
| `GoldenSectionScaleSolverConfig.tol` | 0.01 | Width at which the search stops |

`Quantize(mix, model=..., data=...)` runs it. A dictionary works wherever a typed object
does. In `dynamic` rules, a dictionary changes
only the fields it names. Settings that differ from the defaults are saved in the
config's `meta` section. They do not affect inference.

## Choosing per module with `BestOf`

```python
from gptqmodel.quantization import BestOf, HeldOut, LDLQSolverConfig

solver = BestOf(
    LDLQSolverConfig(damping=0.01),
    LDLQSolverConfig(damping=0.025),
    LDLQSolverConfig(damping=0.1),
    check=HeldOut(fraction=0.2),        # the default
)
```

1. Every fifth calibration batch is held out, for the default fraction of 0.2.
2. Each candidate is solved without the held-out batches.
3. It is scored by its output error on the held-out batches, without damping.
4. The winner is solved again on all batches and installed. Ties keep the earlier one.

The log has one line per module with the chosen setting and each candidate's error.

**Before**

```mermaid
flowchart LR
    B1["Calibration batches"] --> H1["Hessian"]
    H1 --> S1["Solve with damping 0.025"]
    S1 --> I1["Install"]
```

**After**

```mermaid
flowchart LR
    B2["Calibration batches"] --> H2["Hessian of all batches"]
    B2 -- "BestOf only" --> O2["Hessian of held-out batches"]
    H2 --> C2{"BestOf?"}
    C2 -- no --> S2["Solve with the configured settings"]
    C2 -- yes --> F2["Solve each candidate on all minus held-out"]
    O2 --> F2
    O2 --> K2["Score on held-out"]
    F2 --> K2
    K2 -- winner --> S2
    S2 --> I2["Install"]
```

## Cost and limits

- `BestOf` adds one solve per candidate and keeps a second Hessian for each module
  being captured. The model still runs once.
- Held-out scoring keeps FP64 Hessian and weight-difference tiles at most 64 MiB
  each on large layers instead of full-size FP64 copies; see
  [EXL3 held-out scoring scratch](kernel-scratch-lifecycle.md#exl3-held-out-scoring-scratch).
- It needs at least as many batches as the split requires; too few raise an error.
- A module whose data falls entirely on one side of the split uses the first
  candidate, with a warning. This can happen to rarely used experts.
- It cannot be combined with EXL3 projection checkpoints, capture checkpoints or the
  capture batch spool, or with the DeepSeek V4.1 port. Each raises an error. Fixed
  settings work with all of them.
- The candidates of `BestOf` are `LDLQSolverConfig` only. Codebooks and bitrates are
  not candidates, because they change the file size.
- A better score for a module does not prove a better model. Evaluate the saved model.

## Measured on a GPU

Qwen3-0.6B at 3 bits on an NVIDIA H200, with 32 C4 calibration texts and 24,546 scored
positions. Each result was saved and loaded again before scoring. The original
perplexity (PPL) is 25.95. Another job shared the GPU, so times are approximate.

| Setting | KLD | PPL | Quantize time |
| --- | ---: | ---: | ---: |
| Default (damping 0.025) | 0.1831 | 30.15 | 52 s |
| Damping 0.01 | 0.1917 | 30.74 | 51 s |
| Damping 0.1 | 0.1807 | 29.98 | 63 s |
| Scale range 0.2 to 1.6 | 0.1792 | 29.40 | 65 s |
| `BestOf` over the three dampings | 0.1734 | 29.60 | 185 s |

`BestOf` chose damping 0.1 for 156 of the 196 modules, 0.025 for 33 and 0.01 for 7. Its
KLD was 5% below the default and 4% below the best single damping. This is one small
model with few calibration texts, where more damping tends to help; the defaults are
unchanged.

## Tests

`tests/test_exl3_solver_settings.py` covers the settings, saving and loading, the
split, scoring and selection on CPU with a stand-in for the trellis solve. The real
solve is covered by the GPU runs above, not by an automated test.
`tests/test_exl3_solver_memory.py` bounds the scoring scratch on CPU and CUDA and
checks tiled results against the full-plane FP64 reference.
