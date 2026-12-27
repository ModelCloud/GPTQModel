<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Effective weights and fusion

## Effective weight

Compute the linear map on the original model input. If forward multiplies
`x @ R.T` by `W_stored.T`, the reference in `[out, in]` order is
`W_stored @ R`. Exclude bias, adapters and input-dependent quantization.
For the [TWLA fixture](../../../../tests/test_twla.py), reconstruct each entry
as `trit * stored_group_scale + stored_group_shift`. Multiply the matrix
in FP64 by `torch.kron(left.contiguous(), right.T.contiguous())`. Choose
nonsymmetric factors to expose a reversed transpose. Check raw decode
separately where it promises the rotated matrix. Use a tiny fixture for
the explicit Kronecker product.

## Fusion backends

Fusion backend changes must preserve AUTO's native kernel selection. Each newly
admitted kernel needs an explicit native-layout contract and actual-device
numerical tests; a portable substitution or mocked dispatch does not qualify
it. Cover supported activation dtypes, unequal QKV widths, gate/up, native
shape boundaries, workspace and descriptor lifecycle, mutation, direct source
calls, exact packed-weight restoration, and persistent storage. Keep the
kernel inventory and measured device report in
`tests/module_tree/test_fusion_kernel_backends.py` current; unavailable
architectures, dependencies, and formats need explicit coverage reasons.
Model-level fusion eligibility is covered by `gptqmodel-model-plan-tests`.
