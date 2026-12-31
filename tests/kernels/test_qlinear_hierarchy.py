# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

import gptqmodel.nn_modules.qlinear.bitblas as bitblas_module
from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KernelConstraints
from gptqmodel.models._const import DEVICE, PLATFORM
from gptqmodel.nn_modules.qlinear import (
    AWQuantLinear,
    BaseQuantLinear,
    GPTQQuantLinear,
    GroupedQuantLinear,
    PackedGroupedQuantLinear,
)
from gptqmodel.nn_modules.qlinear.bitblas import BitblasLinear
from gptqmodel.nn_modules.qlinear.bitblas_awq import AWQBitBlasKernel
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT


def test_quant_linear_hierarchy_splits_grouped_and_weight_only_kernels():
    assert issubclass(TorchLinear, GPTQQuantLinear)
    assert issubclass(TorchLinear, PackedGroupedQuantLinear)
    assert issubclass(AwqTorchLinear, AWQuantLinear)
    assert issubclass(AwqTorchLinear, PackedGroupedQuantLinear)
    assert issubclass(AwqTorchLinear, GroupedQuantLinear)
    assert not issubclass(TorchFP8Linear, GroupedQuantLinear)
    assert not issubclass(GGUFTorchLinear, GroupedQuantLinear)


def test_awq_hybrid_kernels_do_not_inherit_gptq_only_base_state():
    for cls in (TorchFusedAwqLinear, TorchAtenAwqLinear, TorchCpuAvx512AwqLinear):
        assert issubclass(cls, AWQuantLinear)
        assert not issubclass(cls, GPTQQuantLinear)
        assert not hasattr(cls, "qzero_format")

    assert issubclass(AWQBitBlasKernel, GroupedQuantLinear)
    assert not issubclass(AWQBitBlasKernel, GPTQQuantLinear)
    assert not issubclass(AWQBitBlasKernel, PackedGroupedQuantLinear)
    assert not issubclass(AWQBitBlasKernel, BitblasLinear)
    assert not hasattr(AWQBitBlasKernel, "qzero_format")
    assert not hasattr(AWQBitBlasKernel, "repack_from_gptq")


class _RestrictedContractKernel(GroupedQuantLinear):
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.SHARDS, KERNEL_FEATURE.TRAINING])
    from gptqmodel.nn_modules.qlinear._compile_support import COMPILE_LEVEL
    CONSTRAINTS = KernelConstraints(backends=[], methods=[], formats={}, bits=[4], group_sizes=[128], desc_act=[False], sym=[True], in_features_divisible_by=[1], out_features_divisible_by=[1], pack_dtypes=[torch.int32], dtypes=[torch.float16], devices=[DEVICE.CPU], platforms=[PLATFORM.ALL], adapters=[], compile_level=COMPILE_LEVEL.EAGER)


def test_desc_act_error_names_the_desc_act_contract_not_bits():
    ok, err = _RestrictedContractKernel._validate(
        bits=4,
        group_size=128,
        desc_act=True,
        sym=True,
        pack_dtype=torch.int32,
    )

    assert not ok
    assert "desc_act" in str(err)
    assert "bits" not in str(err)


def test_dynamic_desc_act_error_names_the_desc_act_contract_not_bits():
    ok, err = _RestrictedContractKernel._validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dynamic={"proj": {"desc_act": True}},
    )

    assert not ok
    assert "desc_act" in str(err)
    assert "bits" not in str(err)


def test_bitblas_gptq_kernel_keeps_gptq_only_repack_surface():
    assert issubclass(BitblasLinear, GroupedQuantLinear)
    assert not issubclass(BitblasLinear, PackedGroupedQuantLinear)
    assert hasattr(BitblasLinear, "repack_from_gptq")
    assert not hasattr(BitblasLinear, "repack_from_awq")


def test_base_quant_linear_init_is_method_agnostic():
    params = inspect.signature(BaseQuantLinear.__init__).parameters

    assert "group_size" not in params
    assert "desc_act" not in params
    assert "sym" not in params
    assert "pack_dtype" not in params


def test_grouped_kernels_keep_grouped_runtime_state():
    gptq = TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=False,
    )
    awq = AwqTorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=False,
    )

    for module in (gptq, awq):
        assert module.group_size == 32
        assert module.desc_act is False
        assert module.sym is True
        assert module.pack_dtype == torch.int32
        assert module.smooth_block_size() == 32

    assert gptq.qzero_format() == 1
    assert not hasattr(awq, "_qzeros_format")


def _install_dummy_bitblas(monkeypatch):
    class _DummyConfig:
        A_dtype = "float16"
        W_dtype = "uint4"
        out_dtype = "float16"
        accum_dtype = "float32"
        group_size = 32

    class _DummyMatmul:
        def __init__(self, config):
            self.config = config
            self.lib = object()
            self.weight_transform = None

        @staticmethod
        def retrieve_weight_shape():
            return (1, 1)

    def _fake_get_or_create(self, config, enable_tuning):
        del enable_tuning
        return _DummyMatmul(config)

    def _fake_configure(self, infeatures, outfeatures, params_dtype, enable_tuning, bias, layout, bits):
        del infeatures, outfeatures, params_dtype, enable_tuning, bias, layout, bits
        self.bitblas_matmul = _DummyMatmul(_DummyConfig())

    monkeypatch.setattr(bitblas_module, "BITBLAS_AVAILABLE", True)
    monkeypatch.setattr(bitblas_module, "import_bitblas", lambda: None)
    monkeypatch.setattr(BitblasLinear, "_get_or_create_bitblas_operator", _fake_get_or_create)
    monkeypatch.setattr(AWQBitBlasKernel, "_get_or_create_bitblas_operator", _fake_get_or_create)
    monkeypatch.setattr(BitblasLinear, "_configure_bitblas_matmul", _fake_configure)
    monkeypatch.setattr(AWQBitBlasKernel, "_configure_bitblas_matmul", _fake_configure)
    # The dummy operator stands in for a working BitBLAS install, so make the
    # kernel availability check match it. BitBLAS itself is CUDA-only and
    # rejects ROCm during construction, but this test only inspects the
    # grouped/non-packed runtime state of the module.
    monkeypatch.setattr(BitblasLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))
    monkeypatch.setattr(AWQBitBlasKernel, "cached_validate_once", classmethod(lambda cls: (True, None)))


def test_grouped_nonpacked_kernels_do_not_store_packed_runtime_state(monkeypatch):
    _install_dummy_bitblas(monkeypatch)
    monkeypatch.setattr(QQQLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))

    gptq_bitblas = BitblasLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
    )
    awq_bitblas = AWQBitBlasKernel(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
    )
    qqq = QQQLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=128,
        out_features=128,
        bias=False,
        register_buffers=False,
    )

    for module in (gptq_bitblas, awq_bitblas):
        assert module.group_size == 32
        assert module.desc_act is False
        assert module.sym is True
        assert module.smooth_block_size() == 32
        assert not hasattr(module, "pack_dtype")
        assert not hasattr(module, "pack_dtype_bits")
        assert not hasattr(module, "pack_factor")
        assert not hasattr(module, "pack_np_dtype")
        assert not hasattr(module, "pack_np_math_dtype")
        assert not hasattr(module, "maxq")

    assert qqq.group_size == 128
    assert qqq.desc_act is False
    assert qqq.sym is True
    assert qqq.smooth_block_size() == 128
    assert not hasattr(qqq, "pack_dtype")
    assert not hasattr(qqq, "pack_dtype_bits")
    assert not hasattr(qqq, "pack_factor")
    assert not hasattr(qqq, "pack_np_dtype")
    assert not hasattr(qqq, "pack_np_math_dtype")
    assert qqq.maxq == 15


def test_weight_only_kernels_do_not_store_grouped_runtime_state():
    ok, err = TorchFP8Linear.validate_once()
    if not ok:
        pytest.skip(f"FP8 unavailable: {err}")

    fp8 = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=False,
        weight_scale_method="block",
        weight_block_size=(16, 16),
    )
    gguf = GGUFTorchLinear(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=False,
    )

    for module in (fp8, gguf):
        assert not hasattr(module, "group_size")
        assert not hasattr(module, "desc_act")
        assert not hasattr(module, "sym")
        assert not hasattr(module, "pack_dtype")

    assert fp8.smooth_block_size() == 16
    assert gguf.smooth_block_size() == gguf.gguf_block_size


def test_weight_only_kernels_do_not_declare_grouped_support_metadata():
    for cls in (TorchFP8Linear, GGUFTorchLinear):
        assert not cls.CONSTRAINTS.group_sizes
        assert not cls.CONSTRAINTS.desc_act
        assert not cls.CONSTRAINTS.sym


def test_gptq_quant_linear_buffer_shapes_for_non_word_aligned_out_features():
    """Laguna's g_proj has out_features=48/72, which is a multiple of pack_factor (8) but not pack_dtype_bits (32)."""
    import math

    for out_features in (48, 72):
        layer = TorchLinear(
            bits=4,
            group_size=32,
            sym=True,
            desc_act=False,
            in_features=3072,
            out_features=out_features,
            bias=False,
        )
        expected_qweight_rows = math.ceil(3072 / layer.pack_factor)
        expected_qzeros_cols = math.ceil(out_features / layer.pack_factor)
        assert layer.qweight.shape == (expected_qweight_rows, out_features)
        assert layer.qzeros.shape == (math.ceil(3072 / 32), expected_qzeros_cols)

        # Ensure a checkpoint with the natural packed shapes loads cleanly.
        state = {
            "qweight": torch.zeros((expected_qweight_rows, out_features), dtype=torch.int32),
            "qzeros": torch.zeros((math.ceil(3072 / 32), expected_qzeros_cols), dtype=torch.int32),
            "scales": torch.zeros((math.ceil(3072 / 32), out_features), dtype=torch.float16),
            "g_idx": torch.tensor([i // 32 for i in range(3072)], dtype=torch.int32),
        }
        missing, unexpected = layer.load_state_dict(state, strict=False)
        assert not missing
        assert not unexpected


def test_gptq_quant_linear_loads_legacy_floor_width_qzeros():
    """Issue #6178: a pre-#2983 floor-width qzeros must pad to the current width."""

    layer = TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=48,
        bias=False,
        format=FORMAT.GPTQ,
    )
    # 48 // 32 * 4 = 4 legacy words; ceil(48 * 4 / 32) = 6 current words.
    state = {
        "qweight": torch.zeros((4, 48), dtype=torch.int32),
        "qzeros": torch.full((1, 4), 0x77777777, dtype=torch.int32),
        "scales": torch.zeros((1, 48), dtype=torch.float16),
        "g_idx": torch.tensor([i // 32 for i in range(32)], dtype=torch.int32),
    }

    missing, unexpected = layer.load_state_dict(state, strict=False)

    assert not missing
    assert not unexpected
    assert tuple(layer.qzeros.shape) == (1, 6)
    # The v1 checkpoint is converted to the v2 runtime layout after padding.
    assert torch.equal(
        layer.qzeros,
        torch.full((1, 6), -2004318072, dtype=torch.int32),
    )


def test_gptq_quant_linear_rejects_legacy_floor_width_asymmetric_qzeros():
    layer = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=32,
        out_features=48,
        bias=False,
        format=FORMAT.GPTQ,
    )
    state = {
        "qweight": torch.zeros((4, 48), dtype=torch.int32),
        "qzeros": torch.full((1, 4), 0x77777777, dtype=torch.int32),
        "scales": torch.zeros((1, 48), dtype=torch.float16),
        "g_idx": torch.tensor([i // 32 for i in range(32)], dtype=torch.int32),
    }

    with pytest.raises(ValueError, match="legacy pre-#2983 GPTQ qzeros layout"):
        layer.load_state_dict(state, strict=False)
