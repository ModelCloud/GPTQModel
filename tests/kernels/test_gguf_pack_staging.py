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
@pytest.mark.parametrize("bits", ["q8_0", "q4_k"])
def test_pack_stages_only_complete_row_chunks(monkeypatch, dtype, bits, device):
    linear = torch.nn.Linear(256, 9, bias=False, dtype=dtype, device=device)
    layer = gguf.GGUFTorchLinear(
        bits=bits, group_size=-1, sym=True, desc_act=False, in_features=256, out_features=9, bias=False,
    )
    expected = layer._pack_weight_tensor(linear)
    stages = []
    original = gguf.to_cpu

    def record(tensor, **kwargs):
        stages.append(tensor.shape[0])
        return original(tensor, **kwargs)

    monkeypatch.setattr(gguf, "to_cpu", record)
    monkeypatch.setattr(gguf, "_mlx_quantization_available", lambda: False)
    monkeypatch.setattr(gguf, "_GGUF_PACK_CHUNK_ELEMENTS", 4 * 256)
    layer.pack(linear, None, None)
    assert torch.equal(layer.qweight, expected)
    assert stages == [4, 4, 1]
