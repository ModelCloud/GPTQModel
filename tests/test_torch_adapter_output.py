# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear._adapter_output import adapter_base_dtype, apply_adapter_output, lora_prefill_tile


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_adapter_uses_wide_biased_base_once(dtype):
    x = torch.tensor([[256., 256.]], dtype=dtype)
    bias = torch.tensor([65537.], dtype=torch.float64)
    adapter = Lora(rank=1, lora_A=torch.full((2, 1), 128., dtype=dtype),
                   lora_B=torch.full((1, 1), -1., dtype=dtype))
    assert adapter_base_dtype(x, None, adapter) == torch.float32
    assert adapter_base_dtype(x, bias, adapter) == torch.float64
    base = bias.view(1, 1)
    actual = apply_adapter_output(x, base, adapter)
    torch.testing.assert_close(actual, torch.ones_like(x[:, :1]), atol=0, rtol=0)
    assert base.item() == 65537.


@pytest.mark.parametrize(
    "arch,expected",
    [("sm_89", 4096), ("sm_120", 4096), ("gfx1201", 2048), ("sm_121", 0)],
)
def test_prefill_rechecks_binding_and_layout_before_selecting_tile(arch, expected):
    # Test selection only. CUDA-like metadata makes both dispatch families
    # reachable without allocating a dense model or launching a kernel.
    x = SimpleNamespace(shape=(512, 4096), dtype=torch.float16, is_cuda=True, device=torch.device("meta"))
    adapter = Lora(
        rank=16, lora_A=torch.empty(4096, 16, device="meta", dtype=x.dtype),
        lora_B=torch.empty(16, 4096, device="meta", dtype=x.dtype),
    )
    module = SimpleNamespace(
        bits=4, bias=None, adapter=adapter, in_features=4096, out_features=4096,
        training=False, planar=False,
        _can_use_triton_dequant=lambda: True, _triton_dequant_enabled=True,
        _decoded_weight_fits=lambda dtype: True, pack_dtype=torch.int32,
        scales=torch.empty(32, 4096, dtype=x.dtype, device="meta"),
        g_idx=torch.empty(4096, device="meta", dtype=torch.int32),
        qweight=torch.empty(512, 4096, device="meta", dtype=torch.int32),
        qzeros=torch.empty(32, 512, device="meta", dtype=torch.int32),
    )

    def select():
        return lora_prefill_tile(module, x, False, lambda device: arch)

    with torch.enable_grad():
        assert select() == 0
    with torch.inference_mode():
        assert select() == expected
        module.bias = torch.empty(4096, device="meta")
        assert select() == 0
        module.bias = None
        module.adapter = object()
        assert select() == 0
        module.adapter = adapter
        assert select() == expected
        adapter.lora_A = torch.empty(4096, 16, dtype=x.dtype)
        assert select() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an accelerator")
def test_decode_gate_admits_tuned_architectures(monkeypatch):
    from gptqmodel.nn_modules.qlinear import lora_cuda
    from gptqmodel.nn_modules.qlinear.torch import _fused_arch_key

    arch = _fused_arch_key(torch.device("cuda"))
    if arch not in ("sm_89", "sm_120", "sm_121", "gfx1201"):
        pytest.skip(f"Untuned decode architecture: {arch}")
    x = torch.zeros((1, 4096), dtype=torch.float16, device="cuda")
    base = torch.zeros((1, 4096), dtype=torch.float32, device="cuda")
    adapter = Lora(
        rank=16,
        lora_A=torch.empty((4096, 16), dtype=torch.float16, device="cuda"),
        lora_B=torch.empty((16, 4096), dtype=torch.float16, device="cuda"),
    )
    calls = []

    def fake_decode(x, base, adapter):
        calls.append(arch)
        return base.half()

    monkeypatch.setattr(lora_cuda, "lora16_decode", fake_decode)
    with torch.inference_mode():
        out = apply_adapter_output(x, base, adapter, arch_key=_fused_arch_key)
    assert calls == [arch]
    assert out.dtype == x.dtype
