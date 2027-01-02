# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bits, width", [("q8_0", 256), ("q4_k", 256), ("q8_0", 233), ("q4_k", 233), ("q1_0", 233)])
def test_pack_stages_only_complete_row_chunks(monkeypatch, dtype, bits, width, device):
    linear = torch.nn.Linear(width, 9, bias=False, dtype=dtype, device=device)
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
    assert stages == [4, 4, 1]
