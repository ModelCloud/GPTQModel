# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GGUF MLX dispatch must only select formats Metal can encode (#7904).

Large Q5_0 matrices used to be routed to the MLX packer, which has no Q5_0
encoder, so packing aborted instead of using the CPU/Torch fallback.
"""

import numpy as np
import torch

from gptqmodel.nn_modules.qlinear import gguf as gguf_linear
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear


# Concrete GGUF layouts the Metal packer can encode.  Q5_0 is intentionally
# absent: it has a CPU encoder only.
_MLX_ENCODABLE = frozenset({
    "Q1_0", "Q1_0_G128", "Q2_0", "Q4_0", "Q4_K", "Q4_K_S", "Q4_K_M",
    "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K", "TQ1_0", "TQ2_0",
    "MXFP4", "NVFP4", "Q8_0",
})


def _module(outputs, bits):
    return GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=1024,
        out_features=outputs,
    )


def _install_fake_mlx(monkeypatch, calls):
    monkeypatch.setattr(gguf_linear, "_mlx_quantization_available", lambda: True)

    def fake_mlx(weight, qtype):
        calls.append(qtype)
        if qtype not in _MLX_ENCODABLE:
            raise ValueError(f"MLX GGUF packing supports no {qtype} encoder")
        quantized = gguf_linear._gguf_quantize(weight.numpy(), qtype)
        return torch.from_numpy(np.ascontiguousarray(quantized)).to(torch.uint8)

    monkeypatch.setattr(gguf_linear, "_gguf_quantize_weight_mlx_to_torch", fake_mlx)


def test_large_q5_0_uses_the_cpu_packer(monkeypatch):
    calls = []
    _install_fake_mlx(monkeypatch, calls)

    for outputs in (2047, 2048):
        module = _module(outputs, "q5_0")
        module.pack(torch.nn.Linear(1024, outputs, bias=False), None, None)
        assert module.qweight.shape == (outputs, 1024 // 32 * 22)

    # 2048 rows crosses the MLX element threshold, but Q5_0 has no encoder.
    assert calls == []


def test_large_supported_format_still_uses_mlx(monkeypatch):
    calls = []
    _install_fake_mlx(monkeypatch, calls)

    module = _module(2048, "q8_0")
    module.pack(torch.nn.Linear(1024, 2048, bias=False), None, None)

    assert module.qweight.shape == (2048, 1024 // 32 * 34)
    assert calls == ["Q8_0"]
