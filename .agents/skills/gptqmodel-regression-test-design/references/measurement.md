<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Measurement windows, batching and logit capture

### Measurement windows, batching and logit capture

- For PPL, label token positions and enumerate the original next-token pairs.
  Count each scored target exactly once across overlapping windows, adjacent
  windows and the short tail. Use a position-local model with unequal losses
  to compare the public PPL against the unsliced-row calculation. Real models
  can change their predictions when their available context changes.
- Check padding twice. Pass left- and right-padded mapping rows through
  `build_token_rows` and compare window IDs and scored counts with the
  unpadded row. Keep a real token equal to the pad ID. Separately give
  `mean_negative_log_likelihood` the padded tensors directly. With mask
  `[0, 1, 1, 0]` only position 1 predicts position 2 (zero-based). Compare
  both loss sum and count with that isolated pair. Trimming at ingestion
  can hide a scorer that checks only the target mask.
  [Window tests](../../../../tests/test_measure_windows.py) · [Metric tests](../../../../tests/test_measure_metrics.py)
- For top-k overlap, roll ascending logits over 64 vocabulary entries by
  one place. At `k=1, 4, 32` the expected overlap is `(k-1)/k`. Record the
  shapes of temporary comparison tensors. A full vocabulary mask wastes
  memory at top-1, while a pairwise comparison at `k=32` uses 1,024 booleans
  per position. Check that the largest comparison uses at most
  `min(k², 64)` booleans per position. Include mask creation in the check
  since an in-place scatter can report zero allocated bytes.
- For tiled metrics that return Python scalars, check the workspace limit
  with logits that require gradients and grad mode enabled. Autograd can
  retain full-vocabulary intermediates from earlier tiles until reduction.
  Use saved-tensor hooks to verify that intermediates are never saved for
  backward, and test peak allocation on a shape that spans several tiles.
- For sampled metrics, hold the input rows and sampling cap fixed. Put the
  only changed prediction in a short row beside longer rows, then vary batch
  size to include a partial final batch. Check the sampled position count
  and calculate each metric over the concatenated sample. For normalized
  RMSE, accumulate reference energy across the same elements before dividing.
- Exercise capture through `BaseQModel.measure`. Swap two FP32 logits that
  round to the same FP16 value and assert the top-1 flip and nonzero error.
  On a separate BF16 model, compare a finite logit above 65504 with itself
  and require exact zero divergence. These probes distinguish rounding away
  a real change from introducing one during capture.
