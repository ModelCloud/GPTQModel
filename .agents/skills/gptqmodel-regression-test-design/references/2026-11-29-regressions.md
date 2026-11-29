<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Regression fixtures from the Nov 27–29 audit

The 48 hours ending Nov 29 at 01:00 UTC contained 38 first-parent commits on
`main`, including 32 with `fix(...)` subjects. The previous audit covers the
overlapping replay, solver and processor fixes. Five fixes landed after it.
[Audited revision](https://github.com/ModelCloud/GPTQModel/commit/9123364a60ee154945076b365140144d07032ac4) ·
[Nov 28 audit](2026-11-28-regressions.md)

## Packed checkpoint resume

Three fixes corrected the same assumption in the resume template. A constructor
knows the module geometry, but packing determines the stored bias width, the
NF12 escape-table length, the MACaQ compute buffers' dtype, and the AWQ scale
width. A round trip starting from constructor defaults misses those differences.
The proposal gives kernels ownership of the valid variants and checks a
versioned description of the packed state before installing any module.
[Bias fix](https://github.com/ModelCloud/GPTQModel/pull/4362) ·
[NF12 and MACaQ fix](https://github.com/ModelCloud/GPTQModel/pull/4806) ·
[AWQ fix](https://github.com/ModelCloud/GPTQModel/pull/6161) ·
[Design proposal #6200](https://github.com/ModelCloud/GPTQModel/issues/6200)

For a CPU regression, use the existing adapter fixtures with a real
`AwqTorchLinear.pack`. This example uses BF16 scales and an FP32 bias so a
restore that uses either width for both fields fails. Save it as a test beside
the [AWQ adapter suite](../../../../tests/test_checkpoint_awq_scales_dtype_6153.py).

```python
import torch

from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.utils.offload import restore_disk_offloaded_modules
from test_checkpoint_awq_scales_dtype_6153 import _adapter, _capture, _config


def test_resume_real_awq_torch_pack(tmp_path):
    config = _config()
    dense = torch.nn.Linear(128, 64, dtype=torch.float32)
    with torch.no_grad():
        dense.weight.fill_(0.125)
        dense.bias.fill_(-257)
    packed = AwqTorchLinear(
        bits=4, group_size=128, desc_act=False, sym=True, bias=True,
        in_features=128, out_features=64, format=config.format, register_buffers=True,
    )
    scales = torch.full((64, 1), 0.125, dtype=torch.bfloat16)
    packed.pack(dense, scales, torch.full_like(scales, 8))
    assert packed.scales.dtype == torch.bfloat16 and packed.bias.dtype == torch.float32
    expected = {key: value.detach().clone() for key, value in packed.state_dict().items()}

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path)
    adapter.model.qlinear_kernel = AwqTorchLinear
    state, artifacts = _capture(adapter)
    tree.proj = torch.nn.Linear(128, 64)
    adapter.restore(state, artifacts)
    assert restore_disk_offloaded_modules(tree, device=torch.device("cpu")) == []
    actual = tree.proj.state_dict()
    assert actual.keys() == expected.keys()
    for key, tensor in expected.items():
        torch.testing.assert_close(actual[key], tensor, atol=0, rtol=0)
```

On the pre-fix revision `93f536219`, restore raises
`CheckpointError: checkpoint tensor schema differs: proj`. On the audited
revision, every tensor matches after materialization. Keep the FP16 default
and corrupted-scale controls in the adapter suite. For a data-dependent
shape, extend the populated escape-table case.
[NF12 and MACaQ suite](../../../../tests/test_checkpoint_resume_nf12_macaq_4792.py)

## AWQ token quotas

Single-row sampling first retained every sink, then excluded every sink.
Bounding that share for one-row quotas left the endpoint rule for larger
quotas untouched. Use 64 documents of length 40 with budgets of 64 and 128.
In both plans, batches 0, 8, …, 56 contribute position zero. Its share of
retained rows is 8/64 and 8/128 respectively. Before the multi-row fix the
second plan retained 64/128. Check the selected row identities through
bounded capture too. Use lengths `[0, 7, 5]` with budget four to check that
the empty batch consumes no ordinal and the two contributing batches retain
local rows `[0, 5]` and `[1, 3]`. Keep a fully retained batch as a control.
[First single-row fix](https://github.com/ModelCloud/GPTQModel/pull/5289) ·
[Bounded single-row share](https://github.com/ModelCloud/GPTQModel/pull/5315) ·
[Multi-row fix](https://github.com/ModelCloud/GPTQModel/pull/6159) ·
[Quota suite](../../../../tests/test_awq_token_row_position_5265.py) ·
[Capture suite](../../../../tests/test_awq_token_rows_bounded_capture_5137.py)

## Other fixtures to extend

| Boundary | Trigger and observable result | Landed fixes and existing suites |
| --- | --- | --- |
| Dense load to packing | On supported hardware, load with a typed or enum inference-only backend and quantize with AUTO. Inspect the class that packs the layer. Request the same backend explicitly at quantize time and check the packing error before calibration. Keep a packable inherited backend as a positive control. | [Width selection #6143](https://github.com/ModelCloud/GPTQModel/pull/6143), [inherited selection #6162](https://github.com/ModelCloud/GPTQModel/pull/6162), [backend tests](../../../../tests/test_backend_config.py) |
| Parallel forward cleanup | Keep the resident layer and a weak reference to a replica with a self-bound method. After draining workers, drop other strong references and check the replica dies while cyclic GC is disabled. Exercise normal return and a failed worker. Call the resident layer again. | [Resident layer reuse #4270](https://github.com/ModelCloud/GPTQModel/pull/4270), [replica release #6164](https://github.com/ModelCloud/GPTQModel/pull/6164), [executor tests](../../../../tests/module_tree/test_forward_executor_parallel.py), [converted experts](../../../../tests/test_converted_moe_experts.py) |
| Checkpoint source identity | Represent the same tiny snapshot using the supported per-repository and shared Hugging Face blob layouts. Compare source identity with hashes of the original fixture bytes in both cases. | [Snapshot hashing #4189](https://github.com/ModelCloud/GPTQModel/pull/4189), [shared blobs #6160](https://github.com/ModelCloud/GPTQModel/pull/6160), [source identity tests](../../../../tests/test_checkpoint_path_security.py) |
