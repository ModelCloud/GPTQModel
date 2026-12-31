# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Issue #10663: explicit model-frame weight contract for dense consumers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel import OffloadConfig
from gptqmodel.looper.dequantize_processor import DequantizeProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.weight_only_processor import WeightOnlyProcessor, _mean_abs_error
from gptqmodel.models.base import BaseQModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear, WeightOnlyQuantLinear
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.ftq import FTQModelLinear
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.mlx import (
    GGUFMlxQuantLinear,
    MlxQuantLinear,
    TWLAMlxQuantLinear,
)
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear, TorchQuantEmbeddings
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.quantization.config import FORMAT, GGUFConfig, NF12Config
from gptqmodel.utils.load_policy import PlacementConfig
from tests.kernels.test_gguf_torch_cpu import _oracle_dequantize
from tests.test_sinq import _quantize_and_pack as _pack_sinq
from tests.test_torch_weight_storage import build_case as _build_gptq_case
from tests.test_twla import _make_kernel as _make_twla_kernel
from tests.test_twla import _pack_kernel as _pack_twla_kernel
from tests.test_twla import _row_major_kronecker
from tests.test_twla import _synthetic_layer as _synthetic_twla_layer


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _asymmetric_weight(out_features: int, in_features: int, *, seed: int, dtype=torch.float32) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(out_features, in_features, generator=gen, dtype=torch.float32) * 0.1
    if out_features == in_features:
        w = w + torch.triu(torch.full_like(w, 0.25), diagonal=1)
        assert not torch.allclose(w, w.T, atol=1e-3, rtol=1e-3)
    return w.to(dtype=dtype)


def _assert_caller_owned(module: BaseQuantLinear, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    buffers_before = {name: (id(t), t.shape) for name, t in module.named_buffers()}
    params_before = {name: (id(t), t.shape) for name, t in module.named_parameters()}
    first = module.model_frame_weight(dtype=dtype)
    assert {name: (id(t), t.shape) for name, t in module.named_buffers()} == buffers_before
    assert {name: (id(t), t.shape) for name, t in module.named_parameters()} == params_before
    snapshot = first.detach().clone()
    first.add_(123.0)
    second = module.model_frame_weight(dtype=dtype)
    assert {name: (id(t), t.shape) for name, t in module.named_buffers()} == buffers_before
    assert {name: (id(t), t.shape) for name, t in module.named_parameters()} == params_before
    torch.testing.assert_close(second, snapshot, rtol=0, atol=0)
    return second


def _build_gguf(in_features: int, out_features: int, *, seed: int = 11) -> GGUFTorchLinear:
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(_asymmetric_weight(out_features, in_features, seed=seed))
    module = GGUFTorchLinear(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    ).eval()
    module.pack_original(linear, scales=None, zeros=None)
    return module


def _build_nf12(in_features: int, out_features: int, *, seed: int = 17) -> NF12Linear:
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(_asymmetric_weight(out_features, in_features, seed=seed, dtype=torch.bfloat16))
    module = NF12Linear(
        bits=12,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        dtype=torch.bfloat16,
    ).eval()
    module.pack_original(linear)
    module.post_init()
    return module


def _build_cptc(in_features: int, out_features: int, *, seed: int = 23) -> CPTCLinear:
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(_asymmetric_weight(out_features, in_features, seed=seed))
    module = CPTCLinear(4, in_features, out_features, False, block_size=128, yaqa=False).eval()
    module.pack(linear)
    return module


def _build_ftq(in_features: int, out_features: int, *, seed: int = 29) -> FTQModelLinear:
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(_asymmetric_weight(out_features, in_features, seed=seed))
    module = FTQModelLinear(4, in_features, out_features, bias=False, register_buffers=False).eval()
    module.pack_original(linear)
    return module


@pytest.mark.parametrize("shape", [(32, 5), (32, 32)], ids=["rect", "square"])
@pytest.mark.parametrize("kotms_enabled", [True, False], ids=["rotated", "identity"])
@pytest.mark.parametrize("device", _devices())
def test_twla_model_frame_weight_contract(shape, kotms_enabled, device):
    in_features, out_features = shape
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_twla_layer(
        in_features, out_features, group_size=16, seed=31
    )
    kernel = _make_twla_kernel(
        in_features=in_features, out_features=out_features, group_size=16, dtype=torch.float32, bias=False
    )
    _pack_twla_kernel(
        kernel, linear, trits, scales, shifts, g_idx, left, right, kotms_enabled=kotms_enabled, act_bits=16
    )
    kernel = kernel.to(device).eval()

    assert kernel.supports_model_frame_weight() is True
    assert kernel.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"
    assert kernel.model_frame_weight_dtype() == torch.float32

    w = _assert_caller_owned(kernel)
    assert w.shape == (out_features, in_features)
    assert w.dtype == kernel.model_frame_weight_dtype()
    groups = g_idx.long()
    rotated = trits.float() * scales.half().float()[groups].T + shifts.half().float()[groups].T
    oracle = rotated.double()
    if kotms_enabled:
        oracle = oracle @ _row_major_kronecker(left.double(), right.double())
    torch.testing.assert_close(w, oracle.float().to(device), rtol=0, atol=1e-6)
    torch.testing.assert_close(kernel.dequantize_weight(), rotated.to(device), rtol=0, atol=0)
    torch.testing.assert_close(w, kernel.effective_weight(), rtol=0, atol=0)
    if kotms_enabled:
        assert not torch.allclose(w, kernel.dequantize_weight(), rtol=1e-4, atol=1e-4)
    if in_features == out_features:
        assert not torch.allclose(w, w.T, rtol=1e-4, atol=1e-4)

    x = torch.randn(3, in_features, generator=torch.Generator().manual_seed(32)).to(device)
    torch.testing.assert_close(kernel(x), F.linear(x, w), rtol=1e-5, atol=1e-5)

    # Changing only the activation quantizer leaves the model-frame weight identical.
    kernel_act_q = _make_twla_kernel(
        in_features=in_features, out_features=out_features, group_size=16, dtype=torch.float32, bias=False
    )
    _pack_twla_kernel(
        kernel_act_q, linear, trits, scales, shifts, g_idx, left, right, kotms_enabled=kotms_enabled, act_bits=4
    )
    kernel_act_q = kernel_act_q.to(device).eval()
    torch.testing.assert_close(kernel_act_q.model_frame_weight(), w, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(64, 32), (32, 32)], ids=["rect", "square"])
@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_model_frame_weight_contract(shape, tiling_mode):
    in_features, out_features = shape
    _, _, module = _pack_sinq(
        in_features=in_features,
        out_features=out_features,
        group_size=32,
        tiling_mode=tiling_mode,
        bias=False,
    )
    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "in_out"
    assert module.model_frame_weight_dtype() == torch.float32

    legacy = module.effective_weight()
    assert legacy.shape == (in_features, out_features)
    w = _assert_caller_owned(module)
    assert w.shape == (out_features, in_features)
    assert w.dtype == module.model_frame_weight_dtype()
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    oracle = raw_weight.clone()
    scale = module.sinq_scale.to(device=oracle.device, dtype=torch.float32)
    if scale.ndim == 1:
        oracle.mul_(scale.unsqueeze(-1))
    else:
        tile = module.sinq_tile_rows
        for row_tile in range(scale.shape[0]):
            start = row_tile * tile
            stop = min(start + tile, out_features)
            oracle[:, start:stop].mul_(scale[row_tile].unsqueeze(-1))
    torch.testing.assert_close(w, oracle.T, rtol=0, atol=0)
    torch.testing.assert_close(w, legacy.T, rtol=0, atol=0)
    if in_features == out_features:
        assert not torch.allclose(w, w.T, rtol=1e-4, atol=1e-4)

    x = torch.randn(3, in_features, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(37))
    torch.testing.assert_close(module(x), F.linear(x.float(), w).to(x.dtype), rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("shape", [(37, 5), (32, 32)], ids=["rect", "square"])
def test_gguf_model_frame_weight_contract(shape):
    in_features, out_features = shape
    module = _build_gguf(in_features, out_features)

    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "in_out"
    assert module.model_frame_weight_dtype() == torch.float32

    legacy = module.dequantize_weight()
    assert legacy.shape == (in_features, out_features)
    w = _assert_caller_owned(module)
    assert w.shape == (out_features, in_features)
    assert w.dtype == module.model_frame_weight_dtype()
    oracle = torch.from_numpy(_oracle_dequantize(module.qweight, "Q4_0")[:, :in_features])
    torch.testing.assert_close(w, oracle, rtol=0, atol=0)
    torch.testing.assert_close(w, legacy.T, rtol=0, atol=0)
    if in_features == out_features:
        assert not torch.allclose(w, w.T, rtol=1e-4, atol=1e-4)

    x = torch.randn(3, in_features, dtype=torch.float32, generator=torch.Generator().manual_seed(41))
    torch.testing.assert_close(module(x), F.linear(x, w), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("shape", [(64, 16), (64, 64)], ids=["rect", "square"])
def test_nf12_model_frame_weight_contract(shape):
    in_features, out_features = shape
    module = _build_nf12(in_features, out_features)

    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"
    assert module.model_frame_weight_dtype() == torch.bfloat16

    w_bf16 = _assert_caller_owned(module)
    assert w_bf16.shape == (out_features, in_features)
    assert w_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(w_bf16, module.dequantize_weight(dtype=torch.bfloat16), rtol=0, atol=0)

    w_fp32 = module.model_frame_weight(dtype=torch.float32)
    assert w_fp32.dtype == torch.float32
    torch.testing.assert_close(w_fp32, module.dequantize_weight(dtype=torch.float32), rtol=0, atol=0)
    if in_features == out_features:
        assert not torch.allclose(w_fp32, w_fp32.T, rtol=1e-4, atol=1e-4)

    x = torch.randn(3, in_features, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(43))
    torch.testing.assert_close(module(x), F.linear(x, w_bf16), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("shape", [(128, 16), (128, 128)], ids=["rect", "square"])
def test_cptc_model_frame_weight_contract(shape):
    in_features, out_features = shape
    module = _build_cptc(in_features, out_features)

    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"
    assert module.model_frame_weight_dtype() == torch.float32

    w = _assert_caller_owned(module)
    assert w.shape == (out_features, in_features)
    assert w.dtype == torch.float32
    torch.testing.assert_close(w, module.dequantize_weight(), rtol=0, atol=0)
    if in_features == out_features:
        assert not torch.allclose(w, w.T, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(65, 35), (64, 64)], ids=["rect", "square"])
def test_ftq_model_frame_weight_contract(shape):
    in_features, out_features = shape
    module = _build_ftq(in_features, out_features)

    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"
    assert module.model_frame_weight_dtype() == torch.float32

    w = _assert_caller_owned(module)
    assert w.shape == (out_features, in_features)
    assert w.dtype == torch.float32
    torch.testing.assert_close(w, module.effective_weight(), rtol=0, atol=0)
    if in_features == out_features:
        assert not torch.allclose(w, w.T, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(64, 32), (32, 32)], ids=["rect", "square"])
def test_torch_linear_model_frame_weight_contract(shape):
    in_features, out_features = shape
    source, _ = _build_gptq_case(bits=4, group_size=32, in_features=in_features, out_features=out_features)
    checkpoint = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=True,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    ).eval()
    module.load_state_dict(checkpoint, strict=True)

    assert module.supports_model_frame_weight() is True
    assert module.MODEL_FRAME_WEIGHT_LAYOUT == "in_out"
    legacy = module.effective_weight()
    assert legacy.shape == (in_features, out_features)

    w = _assert_caller_owned(module)
    assert w.shape == (out_features, in_features)
    assert w.dtype == module.model_frame_weight_dtype()
    torch.testing.assert_close(w, legacy.T, rtol=0, atol=0)


def test_bitsandbytes_model_frame_weight_contract():
    pytest.importorskip("bitsandbytes")
    from gptqmodel.nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear

    in_features, out_features = 64, 32
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(_asymmetric_weight(out_features, in_features, seed=53, dtype=torch.float16))
    kernel = BitsAndBytesLinear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        dtype=torch.float16,
        register_buffers=False,
    )
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    kernel.eval()

    assert kernel.supports_model_frame_weight() is True
    assert kernel.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"
    w = _assert_caller_owned(kernel)
    assert w.shape == (out_features, in_features)
    assert w.dtype == kernel.model_frame_weight_dtype()
    torch.testing.assert_close(w, kernel.effective_weight(), rtol=0, atol=0)


def test_unsupported_classes_raise_not_implemented_and_bad_shape_raises_value_error():
    emb = TorchQuantEmbeddings(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=64,
        out_features=16,
        bias=False,
        format=FORMAT.GPTQ,
    ).eval()
    assert emb.supports_model_frame_weight() is False
    with pytest.raises(NotImplementedError):
        emb.model_frame_weight()

    class _UndeclaredBase(BaseQuantLinear):
        def pack(self, *args, **kwargs):
            pass

        def forward(self, x):
            return x

    class _UndeclaredWeightOnly(WeightOnlyQuantLinear):
        def pack(self, *args, **kwargs):
            pass

        def forward(self, x):
            return x

    for cls in (
        TorchFusedLinear,
        TorchAtenLinear,
        MlxQuantLinear,
        TWLAMlxQuantLinear,
        GGUFMlxQuantLinear,
        _UndeclaredBase,
        _UndeclaredWeightOnly,
    ):
        assert cls.MODEL_FRAME_WEIGHT_SUPPORTED is False
        inst = object.__new__(cls)
        nn.Module.__init__(inst)
        inst.in_features = 8
        inst.out_features = 4
        assert inst.supports_model_frame_weight() is False
        with pytest.raises(NotImplementedError):
            inst.model_frame_weight()

    class _BadShape(BaseQuantLinear):
        MODEL_FRAME_WEIGHT_SUPPORTED = True
        MODEL_FRAME_WEIGHT_LAYOUT = "out_in"

        def pack(self, *args, **kwargs):
            pass

        def forward(self, x):
            return x

        def effective_weight(self, *args, **kwargs):
            return torch.zeros(2, 3)

    bad = object.__new__(_BadShape)
    nn.Module.__init__(bad)
    bad.in_features = 8
    bad.out_features = 4
    with pytest.raises(ValueError, match="expected \\(4, 8\\)"):
        bad.model_frame_weight()


class _OneProjection(BaseQModel):
    module_tree = ["model", "layers", "#", {"": ("proj:0",)}]


def _make_one_proj_model(qcfg, in_features: int, out_features: int, *, dtype=torch.bfloat16) -> _OneProjection:
    native = nn.Module()
    native.model = nn.Module()
    native.model.layers = nn.ModuleList([nn.Module()])
    proj = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        proj.weight.copy_(_asymmetric_weight(out_features, in_features, seed=61, dtype=dtype))
    native.model.layers[0].proj = proj
    native.config = SimpleNamespace(
        use_cache=False,
        tie_word_embeddings=False,
        model_type="model_frame_contract_fixture",
    )
    return _OneProjection(model=native.eval(), quantized=False, quantize_config=qcfg, tokenizer=None)


@pytest.mark.parametrize("shape", [(128, 128), (128, 64)], ids=["square", "rect"])
def test_weight_only_processor_measure_weight_error_gguf_orientation(shape):
    in_features, out_features = shape
    qcfg = GGUFConfig(bits="q4_0", smoother=None, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = _make_one_proj_model(qcfg, in_features, out_features, dtype=torch.bfloat16)
    reference_weight = model.model.model.layers[0].proj.weight.detach().clone()

    result = model.quantize(measure_error=True)
    [entry] = result["weight_only_gguf"]
    qmodule = model.model.model.layers[0].proj

    expected = _mean_abs_error(reference_weight, qmodule.dequantize_weight().T)
    assert expected > 0.0
    assert entry["loss"] == f"gguf: {expected:.7f}"
    if in_features == out_features:
        wrong = _mean_abs_error(reference_weight, qmodule.dequantize_weight())
        assert abs(wrong - expected) > 1e-3


def test_weight_only_processor_measure_weight_error_nf12():
    qcfg = NF12Config(offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = _make_one_proj_model(qcfg, 128, 64, dtype=torch.bfloat16)
    reference_weight = model.model.model.layers[0].proj.weight.detach().clone()

    result = model.quantize(measure_error=True)
    [entry] = result["weight_only_nf12"]
    qmodule = model.model.model.layers[0].proj

    expected = _mean_abs_error(reference_weight, qmodule.dequantize_weight(dtype=torch.bfloat16))
    assert entry["loss"] == f"nf12: {expected:.7f}"


def test_weight_only_processor_rejects_unsupported_before_pack_and_mutation(monkeypatch):
    pack_calls = []
    publish_calls = []

    class _UnsupportedDirectPack(WeightOnlyQuantLinear):
        def pack(self, *args, **kwargs):
            pack_calls.append("pack")

        def pack_original(self, *args, **kwargs):
            pack_calls.append("pack_original")

        def forward(self, x):
            return x

    stub = object.__new__(_UnsupportedDirectPack)
    nn.Module.__init__(stub)
    stub.in_features = 32
    stub.out_features = 16

    qcfg = GGUFConfig(bits="q4_0", smoother=None, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = _make_one_proj_model(qcfg, 32, 16, dtype=torch.bfloat16)
    linear = model.model.model.layers[0].proj
    named = NamedModule(linear, name="proj", full_name="model.layers.0.proj", layer_index=0)
    named.state["tp_pad_info"] = {"pad_cols": 4}
    named.state["quant_source_module"] = linear

    proc = object.__new__(WeightOnlyProcessor)
    proc.qcfg = qcfg
    proc.measure_weight_error = True
    proc.cptc_hessian_sketches = None

    monkeypatch.setattr(
        WeightOnlyProcessor,
        "_build_finalize_module",
        lambda self, *args, **kwargs: (stub, _UnsupportedDirectPack),
    )
    monkeypatch.setattr(
        WeightOnlyProcessor,
        "publish_quant_module",
        lambda self, *args, **kwargs: publish_calls.append("published"),
    )

    with pytest.raises(NotImplementedError, match="_UnsupportedDirectPack"):
        proc.submodule_finalize(named, model)

    assert pack_calls == []
    assert publish_calls == []
    assert named.state["tp_pad_info"] == {"pad_cols": 4}
    assert named.state["quant_source_module"] is linear


def test_dequantize_processor_validates_before_pop_optimize_and_pad():
    linear = nn.Linear(8, 4, bias=False, dtype=torch.float32)
    named = NamedModule(linear, name="proj", full_name="layers.0.proj", layer_index=0)
    optimize_calls = []

    class _Unsupported:
        def supports_model_frame_weight(self):
            return False

        def optimize(self):
            optimize_calls.append("called")

    qmap = {"layers.0.proj": _Unsupported()}
    proc = DequantizeProcessor(quantized_modules=qmap)
    with pytest.raises(NotImplementedError):
        proc.process(named)
    assert "layers.0.proj" in qmap
    assert optimize_calls == []
    assert "w_wq_diff" not in named.state
    assert "wq" not in named.state

    class _WrongShape:
        def supports_model_frame_weight(self):
            return True

        def optimize(self):
            optimize_calls.append("wrong_shape")

        def model_frame_weight(self):
            return torch.zeros(8, 4)

    qmap_bad = {"layers.0.proj": _WrongShape()}
    named_bad = NamedModule(linear, name="proj", full_name="layers.0.proj", layer_index=0)
    named_bad.state["tp_pad_info"] = {"pad_cols": 4}
    proc_bad = DequantizeProcessor(quantized_modules=qmap_bad)
    with pytest.raises(ValueError, match="expected \\(4, 8\\)"):
        proc_bad.process(named_bad)
    assert "layers.0.proj" in qmap_bad
    assert "w_wq_diff" not in named_bad.state
    assert "wq" not in named_bad.state


@pytest.mark.parametrize("pad_cols", [0, 4], ids=["unpadded", "padded"])
def test_dequantize_processor_twla_and_sinq_exact_diff(pad_cols):
    # TWLA (out_in, KOTMS enabled)
    trits, scales, shifts, g_idx, twla_lin, left, right = _synthetic_twla_layer(
        32, 5, group_size=16, seed=71
    )
    twla_mod = _make_twla_kernel(
        in_features=32, out_features=5, group_size=16, dtype=torch.float32, bias=False
    )
    _pack_twla_kernel(twla_mod, twla_lin, trits, scales, shifts, g_idx, left, right, kotms_enabled=True)
    twla_named = NamedModule(twla_lin, name="twla", full_name="layers.0.twla", layer_index=0)
    if pad_cols:
        twla_named.state["tp_pad_info"] = {"pad_cols": pad_cols}
    twla_qmap = {"layers.0.twla": twla_mod}
    DequantizeProcessor(quantized_modules=twla_qmap).process(twla_named)
    assert "layers.0.twla" not in twla_qmap
    expected_wq = twla_mod.model_frame_weight()
    expected_ref = twla_lin.weight.data
    if pad_cols:
        expected_wq = torch.cat((expected_wq, expected_wq.new_zeros((5, pad_cols))), dim=1)
        expected_ref = torch.cat((expected_ref, expected_ref.new_zeros((5, pad_cols))), dim=1)
    expected_diff = expected_ref.float() - expected_wq.float()
    assert expected_diff.abs().max().item() > 0.0
    torch.testing.assert_close(twla_named.state["wq"], expected_wq, rtol=0, atol=0)
    torch.testing.assert_close(twla_named.state["w_wq_diff"], expected_diff, rtol=0, atol=0)

    # SINQ (in_out)
    sinq_lin, _, sinq_mod = _pack_sinq(in_features=32, out_features=32, group_size=32, tiling_mode="2d", bias=False)
    sinq_named = NamedModule(sinq_lin, name="sinq", full_name="layers.0.sinq", layer_index=0)
    if pad_cols:
        sinq_named.state["tp_pad_info"] = {"pad_cols": pad_cols}
    sinq_qmap = {"layers.0.sinq": sinq_mod}
    DequantizeProcessor(quantized_modules=sinq_qmap).process(sinq_named)
    assert "layers.0.sinq" not in sinq_qmap
    expected_wq = sinq_mod.model_frame_weight()
    expected_ref = sinq_lin.weight.data
    if pad_cols:
        expected_wq = torch.cat((expected_wq, expected_wq.new_zeros((32, pad_cols))), dim=1)
        expected_ref = torch.cat((expected_ref, expected_ref.new_zeros((32, pad_cols))), dim=1)
    expected_diff = expected_ref.float() - expected_wq.float()
    assert expected_diff.abs().max().item() > 0.0
    torch.testing.assert_close(sinq_named.state["wq"], expected_wq, rtol=0, atol=0)
    torch.testing.assert_close(sinq_named.state["w_wq_diff"], expected_diff, rtol=0, atol=0)
