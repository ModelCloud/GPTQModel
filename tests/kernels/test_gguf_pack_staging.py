# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "bits, width, transposed",
    [
        ("q8_0", 256, False),
        ("q8_0", 256, True),
        ("q4_k", 256, False),
        ("q8_0", 233, False),
        ("q4_k", 233, False),
        ("q1_0", 233, False),
    ],
)
def test_pack_stages_only_complete_row_chunks(monkeypatch, dtype, bits, width, device, transposed):
    linear = torch.nn.Linear(width, 9, bias=False, dtype=dtype, device=device)
    if transposed:
        linear.weight = torch.nn.Parameter(linear.weight.detach().t().contiguous().t())
    layer = gguf.GGUFTorchLinear(
        bits=bits, group_size=-1, sym=True, desc_act=False, in_features=width, out_features=9, bias=False,
    )
    expected = layer._pack_weight_tensor(linear)
    stages = []
    original = gguf.to_cpu

    def record(tensor, **kwargs):
        stages.append(tensor.shape[0])
        return original(tensor, **kwargs)

    monkeypatch.setattr(gguf, "to_cpu", record)
    monkeypatch.setattr(gguf, "_mlx_quantization_available", lambda: False)
    monkeypatch.setattr(gguf, "_GGUF_PACK_CHUNK_ELEMENTS", 4 * layer.padded_in_features)
    layer.pack(linear, None, None)
    assert torch.equal(layer.qweight, expected)
    direct = not transposed and device == "cpu" and dtype == torch.float32 and width == layer.padded_in_features
    assert stages == ([9] if direct else [4, 4, 1])
