# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# GPU=-1
from unittest import mock

import torch

from gptqmodel import OffloadConfig
from gptqmodel.kernel_capabilities import KERNEL_TRAIT
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD, GGUFConfig, QuantizeConfig, RTNConfig
from gptqmodel.utils.model import pack_module


class _DummyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, 1))

    def to(self, *_args, **_kwargs):
        return super().to(*_args, **_kwargs)


class _DummyQuantModule:
    def __init__(self):
        self.bits = 4
        self.pack_dtype = torch.int32

    def to(self, *_args, **_kwargs):
        return self

    def pack(self, **_kwargs):
        pass

    def parameters(self):
        return iter(())

    def buffers(self):
        return iter(())

    def pack_block(self, **_kwargs):
        pass

    def pack_original(self, **_kwargs):
        pass

    def pack_gpu(self, **_kwargs):
        pass

    def qzero_format(self, format: int | None = None):
        if format is not None:
            self._fmt = format
        return getattr(self, "_fmt", 2)


def _run_pack(quant_cfg: QuantizeConfig, requires_v2: bool):
    class DummyKernel(_DummyQuantModule):
        PACK_ARGS = TorchLinear.PACK_ARGS
        TRAITS = frozenset([KERNEL_TRAIT.REQUIRES_FORMAT_V2])
        SUPPORTS = frozenset([])

    dummy_module = DummyKernel()
    q_scales = torch.zeros(1, 1)
    q_zeros = torch.zeros(1, 1, dtype=torch.int32)
    q_g_idx = torch.zeros(1, dtype=torch.int32)

    with mock.patch("gptqmodel.utils.model.convert_gptq_v2_to_v1_format_module") as convert_mock:
        pack_module(
            module=dummy_module,
            layer=_DummyLayer(),
            name="layer",
            scales=q_scales,
            zeros=q_zeros,
            g_idx=q_g_idx,
            quantization=quant_cfg,
        )

    return convert_mock.call_count, dummy_module


def test_pack_module_keeps_runtime_v2_and_marks_the_checkpoint_layout():
    """A v2 kernel must not leave the v1 checkpoint words in memory (#4063)."""

    cfg = QuantizeConfig(bits=4, method=METHOD.GPTQ, format=FORMAT.GPTQ, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=True)
    assert calls == 0
    assert module.qzero_format() == 2
    assert module._checkpoint_format_on_disk == FORMAT.GPTQ


def test_pack_module_skips_for_non_gptq_method():
    cfg = QuantizeConfig(bits=4, method=METHOD.AWQ, format=FORMAT.GEMM, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=True)
    assert calls == 0
    assert not hasattr(module, "_checkpoint_format_on_disk")


def test_pack_module_skips_for_non_gptq_export_method():
    cfg = RTNConfig(bits=4, format=FORMAT.GEMM, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=True)
    assert calls == 0
    assert not hasattr(module, "_checkpoint_format_on_disk")


def test_pack_module_marks_the_checkpoint_layout_for_rtn_gptq_export():
    cfg = RTNConfig(bits=4, format=FORMAT.GPTQ, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=True)
    assert calls == 0
    assert module.qzero_format() == 2
    assert module._checkpoint_format_on_disk == FORMAT.GPTQ


def test_pack_module_skips_for_rtn_gguf_export():
    cfg = GGUFConfig(bits=4, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=True)
    assert calls == 0
    assert not hasattr(module, "_checkpoint_format_on_disk")


def test_pack_module_skips_when_kernel_uses_v1():
    cfg = QuantizeConfig(bits=4, method=METHOD.GPTQ, format=FORMAT.GPTQ, offload=OffloadConfig(enabled=False))
    calls, module = _run_pack(cfg, requires_v2=False)
    assert calls == 0
    assert not hasattr(module, "_checkpoint_format_on_disk")
