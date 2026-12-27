<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Row-normalized codebook fitting checks

## Row-normalized codebook fitting

Test assignment and centroid updates independently. A scale shared by
all members of a cluster cancels from that component's mean, so varying
scales only within a vector can hide an incorrect update.

- **Assignment.** For `[0, 0]` and centers `[1, 0]` and `[0, 2]`, changing
  component scales from `[1, 1]` to `[3, 1]` changes squared distances
  from `[1, 4]` to `[9, 4]`. Check the winning index and distance.
- **Update.** Force one cluster with equally weighted vectors `[0, 0]`
  and `[2, 2]` and respective scales `[1, 3]` and `[3, 1]`. Each
  component uses its own weights `wᵢ × sᵢⱼ²` in both numerator and
  denominator. Expect `[1.8, 0.2]`. Equal scales give `[1, 1]`.
- **Solver.** In a [VPTQ fit](../../../../tests/test_vptq.py), vary scale
  patterns across row blocks. Reconstruct the objective in FP64 from
  stored scales and offsets. For a converged fit, bound the improvement
  from one independent weighted assignment and mean update. Check main
  and residual codebooks against their respective targets.
