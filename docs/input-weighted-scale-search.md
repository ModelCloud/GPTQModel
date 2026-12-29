<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Input-weighted scale search

GPTQ, GPTAQ and FOEM now search for each group's scale instead of taking it from
the group's minimum and maximum. The search minimizes the error of the layer's
output, not of its weights. It is on by default for weights of up to 4 bits and needs
no extra model run.

## Settings

```python
from gptqmodel.quantization import GPTQConfig, MSEConfig

GPTQConfig(bits=4, group_size=32)                       # automatic: weighted search at up to 4 bits
GPTQConfig(bits=4, group_size=32, mse=0)                # off: min/max scales, as before
GPTQConfig(bits=4, group_size=32, mse=2.4)              # another exponent, still weighted
GPTQConfig(
    bits=4, group_size=32,
    mse=MSEConfig(norm=2.0, input_weighted=False),      # the earlier `mse=2.0` search
)
```

| `mse` | Search | Weighted by input energy |
| --- | --- | --- |
| Not set (`norm=None`) | Exponent 2 at up to 4 bits where energy is available, otherwise off | Yes |
| `0` | Off | No |
| A number above 0 | That exponent, at any bit width | Yes, where energy is available |
| `MSEConfig(norm=2.0, input_weighted=False)` | That exponent | No |

An explicit `mse=2.0` on GPTQ therefore gives different scales than earlier releases.
Add `input_weighted=False` to reproduce those. `input_weighted=False` without a
`norm` leaves the search off. Saved checkpoints load as before; this changes how
scales are chosen, not how they are stored.

## Which methods use it

| Method | Automatic | Why |
| --- | --- | --- |
| GPTQ, GPTAQ, FOEM | Yes, up to 4 bits | Their Hessian diagonal is the input energy |
| Qronos, ResComp, QEP, LPCD, MagR with the GPTQ solver | Yes, up to 4 bits | They run on the GPTQ or GPTAQ solver and take its scales. Only LPCD has been checked, on tiny random models: about 10% lower KLD |
| JointQ and GSQ | Through the GPTQ solution they start from | Their own refinement is unchanged |
| G2PTQ | No | Its solver does not pass the energy yet |
| QQQ, ADMM-Q, OSTQuant, QuantEase, VQRound | No; `mse > 0` still runs the unweighted search | Each pairs the search with its own transform or solver, not yet tested with weights |
| AWQ | No | Its clip search already uses recorded activations |
| RTN and other methods without calibration | No | There is no input to measure |

## How it works

A Hessian is `H = sum(x x^T)`, so `H[j, j]` is the total squared input of column `j`.
For each group the search tries progressively smaller ranges and keeps the one with
the lowest `sum_j H[j, j] * |q_j - w_j|^p`. With `p = 2` this is the diagonal part of
the output error GPTQ itself minimizes.

- The energy is read before damping, so changing the damping does not change scales.
- Columns that never receive input get no weight.
- Energies follow their columns through `desc_act`, `act_group_aware` and static groups.
- A module without calibration data uses the fallback, without a weighted search.
- Scaling all energies by one factor changes nothing; they are normalized first.

**Before**

```mermaid
flowchart LR
    H1["Hessian"] --> S1["GPTQ solve"]
    W1["Weights of a group"] --> M1{"mse above 0?"}
    M1 -- "no, default" --> R1["Scale from min and max"]
    M1 -- yes --> E1["Search on weight error"]
    R1 --> S1
    E1 --> S1
```

**After**

```mermaid
flowchart LR
    H2["Hessian"] --> S2["GPTQ solve"]
    H2 -- "raw diagonal" --> D2{"mse setting"}
    W2["Weights of a group"] --> D2
    D2 -- "not set, up to 4 bits" --> E2["Search on output error, exponent 2"]
    D2 -- "not set, above 4 bits" --> R2["Scale from min and max"]
    D2 -- "above 0" --> F2["Search on output error, given exponent"]
    D2 -- "0" --> R2
    E2 --> S2
    F2 --> S2
    R2 --> S2
```

## Measured effect

Qwen3-0.6B was quantized on a CPU with 32 C4 training texts and compared with the
original model on 16,010 token positions from C4 validation. KLD is the divergence
from the original model's predictions; lower is better. The original perplexity (PPL)
is 25.86. The new default is on for the first six rows and off for the rest.

| Weights | Group | KLD, search off | KLD, weighted search | Change | PPL, off | PPL, weighted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTQ 3-bit | 32 | 0.4553 | 0.3135 | -31% | 36.99 | 32.77 |
| GPTQ 4-bit | 32 | 0.1080 | 0.0865 | -20% | 28.02 | 27.26 |
| GPTQ 4-bit | 128 | 0.1594 | 0.1189 | -25% | 28.89 | 28.10 |
| GPTQ 4-bit asymmetric | 128 | 0.1223 | 0.1102 | -10% | 28.34 | 27.83 |
| GPTAQ 4-bit | 128 | 0.1317 | 0.1060 | -20% | 28.20 | 27.82 |
| FOEM 4-bit | 128 | 0.1597 | 0.1210 | -24% | 28.64 | 28.16 |
| GPTQ 5-bit | 32 | 0.02968 | 0.02839 | -4% | 26.27 | 25.89 |
| GPTQ 5-bit | 128 | 0.04129 | 0.04165 | +1% | 26.42 | 26.47 |
| GPTQ 6-bit | 32 | 0.00968 | 0.00977 | +1% | 26.16 | 26.03 |
| GPTQ 6-bit | 128 | 0.01456 | 0.01666 | +14% | 25.74 | 26.18 |
| GPTQ 8-bit | 32 | 0.00178 | 0.00203 | +14% | 25.88 | 25.87 |
| GPTQ 8-bit | 128 | 0.00265 | 0.00335 | +27% | 25.90 | 25.97 |

The search helps when codes are coarse and clipping a few outliers buys a finer step.
At 8 bits the step is already fine, and clipping mostly adds error. That is why the
automatic search stops at 4 bits.

Weighting matters beyond the search itself: at 4 bits with groups of 32, the unweighted
search gave a KLD of 0.0940, between "off" (0.1080) and "weighted" (0.0865).

The same model on an NVIDIA H200, with 32 other C4 texts and 24,546 scored positions,
gave similar gains:

| Weights | Group | KLD, search off | KLD, weighted search | Change | PPL, off | PPL, weighted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTQ 3-bit | 32 | 0.4650 | 0.3182 | -32% | 38.33 | 32.36 |
| GPTQ 4-bit | 128 | 0.1577 | 0.1212 | -23% | 28.87 | 28.26 |

This is one small model with two calibration sets. Larger models, other architectures
and task scores have not been measured.

## Cost

- **Time.** Quantizing this model at 4 bits took 250 s instead of 176 s with groups of
  128, and 246 s instead of 150 s with groups of 32. Other jobs shared the machine.
- **CUDA, whole run.** On the H200, quantizing this model took 31 s instead of 29 s at 4 bits
  with groups of 128, and 111 s instead of 107 s at 3 bits with groups of 32. Capture and
  replay take most of that time. Another job shared the GPU, and one 4-bit run took 59 s.
- **CUDA, one layer.** The solve alone slows down more, most of all with large groups and
  many rows. Medians of seven alternating runs:

  | Columns x rows | Bits | Group | Search off | Weighted search | Ratio |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 4096 x 4096 | 4 | 32 | 0.398 s | 0.481 s | 1.2x |
  | 4096 x 4096 | 4 | 128 | 0.030 s | 0.084 s | 2.8x |
  | 4096 x 12288 | 4 | 128 | 0.051 s | 0.205 s | 4.0x |

- **Apple.** The fused Metal paths for GPTQ, GPTAQ and FOEM fit min/max scales only.
  The automatic search therefore uses the slower general path at up to 4 bits.
  `mse=0` restores the fused paths.

## Tests

`tests/test_mse_input_weighting.py` checks the objective against a direct
calculation, column order in every ordering mode, unused columns, damping
independence, the bit limit, which methods search, and that settings survive saving and loading.
