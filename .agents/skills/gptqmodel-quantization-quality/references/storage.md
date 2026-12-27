<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# State transfer, scale selection and storage

## Quantizer state transfer

`load_state_dict` writes buffers without calling `find_params`. A successful
copy can leave a host readiness flag or nonpersistent code bounds describing
the previous grid. Probe immediately after load, before fitting again.

- For [QQQ readiness](../../../../tests/test_qqq_quantizer.py), transfer a fitted
  grid into an unfitted peer of matching shape with both copy and
  `assign=True`. For the symmetric four-bit affine grid fitted on
  `[[1.0, 0.27]]` with group size 128, require `ready()` and output
  `torch.tensor([[7.0, 2.0]]) * (2 / 15)` on CPU. Load unfitted state into a
  fresh fitted peer and check that readiness clears and the input passes
  through unchanged.
- For [GPTQ and QQQ bounds](../../../../tests/test_quantizer_prepared_grid.py),
  fit separate symmetric four-bit groups of 128 at `-61440` and `-61408`
  with the same FP16 fit limits. Warm the destination with a `-61440` probe
  and prove the bounds differ before loading. Transfer in both directions
  using fresh pairs. Require the source bounds, identical probe output and
  finite FP16 storage. Keep derived bounds out of the serialized state.
- For [packed decoders](../../gptqmodel-regression-test-design/references/packed-validation.md#packed-checkpoint-validation),
  change the layout while preserving byte count. Check the first decode
  after state transfer and inspect scale bits in their logical floating dtype.

## Scale candidates and checkpoint storage

Exercise both failure boundaries in [A-SINQ](../../../../tests/test_sinq.py).
Keep the real fit, scoring and packer in the test.

- **Invalid fold.** A finite positive input scale can overflow a product
  or division. Try FP32 weights of `1e20` with a scale of `1e30`, and a
  tiny divisor such as `1e-40`. Require a representability error and pair
  it with a valid extreme. Cover uniform and NF4 fits and both tiling modes.
- **Invalid storage.** Use the eight-point uniform grid from
  `test_sinq_awq_uniform_search_falls_back_when_candidate_scale_overflows`.
  Compare each fit with plain SINQ by projecting the weight error on the
  same tokens in FP64. Find a lower-error fit whose finite positive row scale becomes
  zero or infinity in FP16. With only that challenger and a packable plain
  fit, require the identity result (`None`). Add a storable improvement and
  require it to win. Quantize with that scale, check finite positive FP16
  row scales and run `SinqLinear.pack` and `post_init`. A codebook-only
  guard can leave uniform search selecting an unpackable winner.

Also pass a non-finite activation through model-level capture with finite
weights. Scale-grid repair can produce finite scales while the projection
loss remains non-finite. Require a calibration error for that loss and a
valid result on the same model with finite activations. Check mixed input
widths in a separate run so capture skips only the incompatible target and
continues calibrating a valid sibling.
