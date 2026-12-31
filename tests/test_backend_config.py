# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Typed backend selection, API forwarding and execution-policy ownership."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

import gptqmodel.backend as configs
from gptqmodel import DtypeConfig, GPTQModel, MarlinConfig, OffloadConfig, SDPAttn
from gptqmodel.backend import BACKEND, BackendConfig, RuntimeConfig, TorchConfig
from gptqmodel.models._const import DEVICE, PLATFORM
from gptqmodel.models.base import resolve_pack_backend
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.quantization import config as qconfig
from gptqmodel.utils.backend import normalize_backend
from gptqmodel.utils.backend_config import (
    inherited_quantize_backend,
    resolve_backend_config,
    resolve_quantize_backend,
)
from gptqmodel.utils.importer import select_quant_linear
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config, resolve_kernel_config
from gptqmodel.utils.load_policy import PlacementConfig


CONFIG_CLASSES = [
    getattr(configs, name) for name in configs.__all__
    if name != "BackendConfig" and issubclass(getattr(configs, name), BackendConfig)
]


@pytest.fixture(autouse=True)
def restore_policy():
    previous = get_kernel_config()
    yield
    configure_kernel(previous)


def test_backend_identity_is_fixed_and_base_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        BackendConfig()
    config = MarlinConfig(fp32=False)
    assert config.backend is BACKEND.MARLIN
    with pytest.raises(TypeError):
        MarlinConfig(backend=BACKEND.GPTQ_TORCH)
    with pytest.raises(FrozenInstanceError):
        config.backend = BACKEND.GPTQ_TORCH
    with pytest.raises(FrozenInstanceError):
        config.fp32 = True
    with pytest.raises(TypeError):
        MarlinConfig(streaming=True)


def test_existing_gguf_quantization_export_keeps_its_identity():
    from gptqmodel import GGUFConfig
    from gptqmodel.quantization import GGUFConfig as QuantizeGGUFConfig

    assert GGUFConfig is QuantizeGGUFConfig
    assert configs.GGUFTorchConfig().backend is BACKEND.GGUF_TORCH


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES)
def test_typed_defaults_preserve_existing_execution_defaults(config_cls):
    config = config_cls()
    assert isinstance(config, BackendConfig)
    selected, policy = resolve_backend_config(config)
    assert selected is config.backend
    assert policy.to_dict() == KernelConfig().to_dict()
    assert normalize_backend(config) is config.backend


@pytest.mark.parametrize("selector", [BACKEND.MARLIN, "marlin", "MARLIN", "gptq_marlin", "awq_marlin"])
def test_enum_and_string_compatibility(selector):
    selected, policy = resolve_backend_config(selector)
    assert selected is BACKEND.MARLIN
    assert policy is None


@pytest.mark.parametrize("config_cls,options", [
    (MarlinConfig, {"fp32": 1}),
    (TorchConfig, {"stream_tile": 0}),
    (TorchConfig, {"streaming": "yes"}),
    (configs.AwqTritonConfig, {"schedule": "typo"}),
    (configs.SwordfishConfig, {"dense_m": -1}),
    (configs.GGUFCPPConfig, {"threads": False}),
    (configs.ParoTritonConfig, {"decode_max_rows": 0}),
    (RuntimeConfig, {"cpu_pack_workers": -1}),
])
def test_invalid_options_fail_at_construction(config_cls, options):
    with pytest.raises((TypeError, ValueError)):
        config_cls(**options)


def test_shared_runtime_and_backend_options_are_composed_without_global_mutation():
    previous = get_kernel_config()
    _, policy = resolve_backend_config(MarlinConfig(fp32=False), runtime=RuntimeConfig(cpu_pack_workers=2))
    assert policy.marlin_fp32 is False
    assert policy.cpu_pack_workers == 2
    assert get_kernel_config() is previous


def test_conflicting_policies_fail_before_checkpoint_access():
    with pytest.raises(TypeError, match="kernel="):
        GPTQModel.load("does-not-exist", runtime=RuntimeConfig(cpu_workers=2), kernel=KernelConfig(cpu_workers=3))


def test_shared_runtime_composes_resources_and_numerics():
    qcfg = QuantizeConfig(runtime=RuntimeConfig(cpu_workers=2, cpu_bf16x3_matmul=False))
    policy = resolve_kernel_config(qcfg)
    assert policy.cpu_workers == 2 and policy.cpu_bf16x3_matmul is False


def test_shared_runtime_is_not_checkpoint_metadata():
    qcfg = QuantizeConfig(runtime=RuntimeConfig(cpu_pack_workers=2))
    assert resolve_kernel_config(qcfg).cpu_pack_workers == 2
    payload = qcfg.to_dict()
    assert "runtime" not in payload
    assert "runtime" not in payload.get("meta", {})
    assert "kernel" not in payload


def test_quantization_retains_and_can_replace_a_typed_load_choice():
    qcfg = QuantizeConfig(runtime=RuntimeConfig(cpu_pack_workers=2))
    resolve_quantize_backend(MarlinConfig(fp32=False), qcfg)
    selected, policy = resolve_quantize_backend("auto", qcfg, inherit=True)
    assert selected is BACKEND.MARLIN
    assert policy.marlin_fp32 is False
    assert policy.cpu_pack_workers == 2
    selected, policy = resolve_quantize_backend(TorchConfig(streaming=True), qcfg, inherit=True)
    assert selected is BACKEND.GPTQ_TORCH
    assert policy.torch_streaming is True
    assert policy.marlin_fp32 is True
    selected, _ = resolve_quantize_backend(BACKEND.MARLIN, qcfg, inherit=True)
    assert selected is BACKEND.MARLIN


def _gptq_config():
    return QuantizeConfig(bits=4, group_size=128, placement=PlacementConfig(device="cuda:0"))


def test_an_inherited_inference_only_backend_is_not_the_pack_backend(monkeypatch):
    """A Marlin load selection cannot pack, so quantize() must not inherit it.

    Before #6154 the documented ``load(..., backend=MarlinConfig(...))`` +
    ``quantize()`` flow died in the pack validation, before calibration.
    """

    # The assertion is about the backend-config decision (Marlin is a load
    # target that cannot pack), not about the CUDA runtime. Let validation
    # succeed so selection reaches the pack check on a CPU host too.
    from dataclasses import replace
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, platforms=[PLATFORM.ALL]))
    monkeypatch.setattr(
        MarlinLinear, "cached_validate_once", classmethod(lambda cls: (True, None))
    )
    monkeypatch.setattr(
        MarlinLinear, "validate_device", classmethod(lambda cls, _device: None)
    )

    qcfg = _gptq_config()
    resolve_quantize_backend(MarlinConfig(fp32=False), qcfg)
    retained = inherited_quantize_backend(qcfg, BACKEND.AUTO)
    selected, _ = resolve_quantize_backend(BACKEND.AUTO, qcfg, inherit=True)

    assert retained is not None
    assert selected is BACKEND.MARLIN
    # The exact error the documented flow raised.
    with pytest.raises(ValueError, match="cannot pack quantized weights"):
        select_quant_linear(
            bits=qcfg.runtime_bits,
            group_size=qcfg.group_size,
            desc_act=qcfg.desc_act,
            sym=qcfg.sym,
            backend=selected,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            device="cuda:0",
            pack=True,
            pack_dtype=qcfg.pack_dtype,
        )
    assert (
        resolve_pack_backend(retained, selected, qcfg, FORMAT.GPTQ, METHOD.GPTQ)
        is BACKEND.AUTO
    )


def test_an_explicit_quantize_backend_is_not_inherited():
    """``quantize(backend=...)`` stays the caller's choice, so it still raises."""

    qcfg = _gptq_config()
    resolve_quantize_backend(MarlinConfig(fp32=False), qcfg)

    assert inherited_quantize_backend(qcfg, BACKEND.MARLIN) is None
    assert (
        resolve_pack_backend(None, BACKEND.MARLIN, qcfg, FORMAT.GPTQ, METHOD.GPTQ)
        is BACKEND.MARLIN
    )


def test_a_packable_retained_backend_is_kept():
    qcfg = QuantizeConfig(bits=4, group_size=128, placement=PlacementConfig(device="cpu"))
    resolve_quantize_backend(BACKEND.GPTQ_TORCH, qcfg)
    retained = inherited_quantize_backend(qcfg, BACKEND.AUTO)
    selected, _ = resolve_quantize_backend(BACKEND.AUTO, qcfg, inherit=True)

    assert selected is BACKEND.GPTQ_TORCH
    assert (
        resolve_pack_backend(retained, selected, qcfg, FORMAT.GPTQ, METHOD.GPTQ)
        is BACKEND.GPTQ_TORCH
    )


@pytest.mark.parametrize("device", [DEVICE.CPU, DEVICE.ROCM])
def test_an_unselectable_retained_backend_is_not_the_pack_backend(device):
    """A backend that cannot serve the quantize device falls back to AUTO."""

    qcfg = QuantizeConfig(bits=4, group_size=128, placement=PlacementConfig(device=device))
    resolve_quantize_backend(BACKEND.MARLIN, qcfg)
    retained = inherited_quantize_backend(qcfg, BACKEND.AUTO)
    selected, _ = resolve_quantize_backend(BACKEND.AUTO, qcfg, inherit=True)

    assert retained is BACKEND.MARLIN
    assert selected is BACKEND.MARLIN
    assert (
        resolve_pack_backend(retained, selected, qcfg, FORMAT.GPTQ, METHOD.GPTQ)
        is BACKEND.AUTO
    )


@pytest.mark.parametrize(
    ("config_cls", "expected"),
    [(qconfig.AWQConfig, BACKEND.AWQ_GEMM), (qconfig.RTNConfig, BACKEND.AUTO)],
)
def test_retained_awq_gemm_uses_the_mixed_width_pack_contract(monkeypatch, config_cls, expected):
    from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear

    # Exercise the real width gate without the native extension or a GPU.
    monkeypatch.setattr(AwqGEMMLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))
    monkeypatch.setattr(AwqGEMMLinear, "validate_device", classmethod(lambda cls, device: None))
    qcfg = config_cls(
        bits=4,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        dynamic={"model.layers.0.mlp.down_proj": {"bits": 8}},
    )
    backend = BACKEND.AWQ_GEMM

    assert resolve_pack_backend(backend, backend, qcfg, FORMAT.GEMM, qcfg.export_quant_method()) is expected


def test_quantize_falls_back_from_an_inherited_auto_trainable_backend(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel import CalibrationConfig
    from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
    from tests.tiny_tokenizer import write_tiny_tokenizer

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        LlamaForCausalLM(config).save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=config.vocab_size)
    qcfg = qconfig.QQQConfig(bits=4, group_size=128, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, backend=BACKEND.AUTO_TRAINABLE, dtypes=DtypeConfig(compute=torch.float16))
    calibration = CalibrationConfig(
        dataset=[{"input_ids": list(range(start, start + 24))} for start in (4, 23, 49)],
        min_length=1,
    )

    with pytest.raises(NotImplementedError, match="does not support training"):
        model.quantize(calibration, backend=BACKEND.AUTO_TRAINABLE)
    model.quantize(calibration)

    assert model.quantize_backend is BACKEND.QQQ_TORCH
    packed = model.model.get_submodule("model.layers.0.self_attn.q")
    assert isinstance(packed, QQQTorchLinear)
    assert packed.B.any()


# (config factory, quantize device, IS_ROCM, triton_mxfp4_available) -> AUTO pack backend.
_DEFAULT_PACK_BACKEND_CASES = [
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMM, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_GEMM),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMM, placement=PlacementConfig(device=d)), DEVICE.CUDA, True, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMM, placement=PlacementConfig(device=d)), "npu:0", False, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.AWQConfig(bits=8, format=FORMAT.GEMM, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.RTNConfig(format=FORMAT.GEMM, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.AWQConfig(format=FORMAT.BITBLAS, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_BITBLAS),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMV, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_GEMV),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMV, placement=PlacementConfig(device=d)), "cuda:0", True, False, BACKEND.AWQ_GEMV_TRITON),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMV, placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.AWQConfig(format=FORMAT.GEMV_FAST, placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AWQ_GEMV_FAST),
    (lambda d: qconfig.AWQConfig(format=FORMAT.LLM_AWQ, placement=PlacementConfig(device=d)), "cuda:0", True, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.AWQConfig(format=FORMAT.LLM_AWQ, placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.AWQ_TORCH),
    (lambda d: qconfig.QQQConfig(placement=PlacementConfig(device=d)), torch.device("cuda", 0), False, False, BACKEND.AUTO),
    (lambda d: qconfig.QQQConfig(placement=PlacementConfig(device=d)), "cuda:0", True, False, BACKEND.QQQ_TORCH),
    (lambda d: qconfig.QQQConfig(placement=PlacementConfig(device=d)), "npu:0", False, False, BACKEND.QQQ_TORCH),
    (lambda d: qconfig.MacaqConfig(placement=PlacementConfig(device=d)), "cuda:0", False, True, BACKEND.MACAQ_TRITON),
    (lambda d: qconfig.MacaqConfig(placement=PlacementConfig(device=d)), "rocm", True, True, BACKEND.MACAQ_TRITON),
    (lambda d: qconfig.MacaqConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.MACAQ_TORCH),
    (lambda d: qconfig.MacaqConfig(placement=PlacementConfig(device=d)), "cpu", False, True, BACKEND.MACAQ_TORCH),
    (lambda d: qconfig.VPTQConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.VPTQ_TORCH),
    (lambda d: qconfig.NF12Config(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.NF12),
    (lambda d: qconfig.CPTCConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.CPTC),
    (lambda d: qconfig.ParoConfig(placement=PlacementConfig(device=d)), "cuda:0", True, False, BACKEND.PARO_CUDA),
    (lambda d: qconfig.EXL3Config(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.EXL3_EXLLAMA_V3),
    (lambda d: qconfig.GGUFConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.AUTO),
    (lambda d: qconfig.BitsAndBytesConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.BITSANDBYTES),
    (lambda d: qconfig.GPTQConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.GPTQConfig(gptaq={}, placement=PlacementConfig(device=d)), DEVICE.ROCM, True, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.ADMMQConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.QuantEaseConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.VQRoundConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.RTNConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.GPTQ_TORCH),
    (lambda d: qconfig.ReCastConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.RECAST_TORCH),
    (lambda d: qconfig.ReCastConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.RECAST_TORCH),
    (lambda d: qconfig.AffineQuantConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.AFFINEQUANT_TORCH),
    (lambda d: qconfig.AffineQuantConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AFFINEQUANT_TORCH),
    (lambda d: qconfig.FlatQuantConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.FLATQUANT_TORCH),
    (lambda d: qconfig.FlatQuantConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.FLATQUANT_TORCH),
    (lambda d: qconfig.DuQuantConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.DUQUANT_TORCH),
    (lambda d: qconfig.DuQuantConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.DUQUANT_TORCH),
    (lambda d: qconfig.DuQuantConfig(placement=PlacementConfig(device=d)), "rocm", True, False, BACKEND.DUQUANT_TORCH),
    (lambda d: qconfig.GPTVQConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.GPTVQ_TORCH),
    (lambda d: qconfig.GPTVQConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.GPTVQ_TORCH),
    (lambda d: qconfig.AAACConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.AAAC_TORCH),
    (lambda d: qconfig.AAACConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.AAAC_TORCH),
    (lambda d: qconfig.AAACConfig(placement=PlacementConfig(device=d)), "rocm", True, False, BACKEND.AAAC_TORCH),
    (lambda d: qconfig.SpQRConfig(placement=PlacementConfig(device=d)), "cpu", False, False, BACKEND.SPQR_TORCH),
    (lambda d: qconfig.SpQRConfig(placement=PlacementConfig(device=d)), "cuda:0", False, False, BACKEND.SPQR_TORCH),
    (lambda d: qconfig.SpQRConfig(placement=PlacementConfig(device=d)), "rocm", True, False, BACKEND.SPQR_TORCH),
]


def _auto_pack_backend(monkeypatch, make_config, device, is_rocm, mxfp4):
    from gptqmodel.models import base
    from gptqmodel.utils import macaq_triton

    monkeypatch.setattr(base, "IS_ROCM", is_rocm)
    monkeypatch.setattr(macaq_triton, "triton_mxfp4_available", lambda device=None: mxfp4)
    qcfg = make_config(device)
    format_code = qconfig.resolve_quant_format(qcfg.format, qcfg.method)
    return base.default_pack_backend(qcfg, format_code, qcfg.export_quant_method())


@pytest.mark.parametrize(("make_config", "device", "is_rocm", "mxfp4", "expected"), _DEFAULT_PACK_BACKEND_CASES)
def test_default_pack_backend_per_method_format_and_device(monkeypatch, make_config, device, is_rocm, mxfp4, expected):
    assert _auto_pack_backend(monkeypatch, make_config, device, is_rocm, mxfp4) is expected


def test_default_pack_backend_rejects_non_gemm_awq_on_npu(monkeypatch):
    with pytest.raises(ValueError, match="NPU AWQ quantization requires FORMAT.GEMM"):
        _auto_pack_backend(
            monkeypatch, lambda d: qconfig.AWQConfig(format=FORMAT.GEMV, placement=PlacementConfig(device=d)), "npu:0", False, False
        )


@pytest.mark.parametrize(
    ("make_config", "device", "requested", "expected"),
    [
        (lambda d: qconfig.QQQConfig(placement=PlacementConfig(device=d)), "cpu", BACKEND.AUTO, BACKEND.QQQ_TORCH),
        (lambda d: qconfig.AWQConfig(format=FORMAT.GEMV, placement=PlacementConfig(device=d)), "cpu", None, BACKEND.AWQ_TORCH),
        (lambda d: qconfig.ParoConfig(placement=PlacementConfig(device=d)), "cpu", BACKEND.AUTO, BACKEND.PARO_CUDA),
        (lambda d: qconfig.GPTQConfig(placement=PlacementConfig(device=d)), "cpu", BACKEND.GPTQ_TORCH, BACKEND.GPTQ_TORCH),
        (lambda d: qconfig.SpQRConfig(placement=PlacementConfig(device=d)), "cpu", BACKEND.AUTO, BACKEND.SPQR_TORCH),
        (lambda d: qconfig.DuQuantConfig(placement=PlacementConfig(device=d)), "cpu", BACKEND.AUTO, BACKEND.DUQUANT_TORCH),
    ],
)
def test_quantize_packs_with_the_default_backend(monkeypatch, make_config, device, requested, expected):
    """quantize() records the AUTO default and validates that same backend."""

    from gptqmodel.models import base

    class Validated(Exception):
        pass

    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise Validated

    monkeypatch.setattr(base, "IS_ROCM", False)
    monkeypatch.setattr(base, "select_quant_linear", capture)
    model = SimpleNamespace(
        model_local_path=None,
        quantize_config=make_config(device),
        model=SimpleNamespace(dtype=torch.bfloat16),
        quantized=False,
        _normalize_embed_quant_config=lambda embed: None,
        support_batch_quantize=True,
        _calibration_batch_size=lambda calibration: 1,
    )
    with pytest.raises(Validated):
        base.BaseQModel.quantize(model, backend=requested)

    assert model.quantize_backend is expected
    assert seen["backend"] is expected
    assert seen["pack"] is True


def test_quantization_retains_independent_kernel_options_after_a_typed_load():
    qcfg = QuantizeConfig(runtime=RuntimeConfig(cpu_bf16x3_matmul=False))
    resolve_quantize_backend(MarlinConfig(fp32=False), qcfg)
    _, policy = resolve_quantize_backend(BACKEND.AUTO, qcfg, inherit=True)
    assert policy.marlin_fp32 is False and policy.cpu_bf16x3_matmul is False


@pytest.mark.parametrize("source", [False, True])
def test_public_entry_points_forward_typed_selection(monkeypatch, tmp_path, source):
    from gptqmodel.models import auto

    captured = {}
    # Current GPTQModel.load logs the resource budget on the returned model.
    result = SimpleNamespace(log_budget=lambda: None)

    def receive(**kwargs):
        captured.update(kwargs)
        return result

    definition = SimpleNamespace(_load_quantized=receive, _load_source=receive)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: definition)
    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda *args, **kwargs: False)
    monkeypatch.setattr(auto, "native_floatx_source_format", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, "_kick_quantize_prewarms", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, "_prebuild_device_thread_pool", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: SimpleNamespace(model_type="llama"))
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda *args: not source)
    kwargs = {"backend": MarlinConfig(fp32=False), "attn": SDPAttn()}
    if source:
        kwargs["quantization"] = QuantizeConfig(runtime=RuntimeConfig(cpu_pack_workers=2))
    assert GPTQModel.load(str(tmp_path), **kwargs) is result
    assert captured["attn"] is kwargs["attn"]
    assert "attn_implementation" not in captured
    if source:
        # The model definition re-resolves the caller's own arguments against
        # the same config, so it receives them unchanged.
        qcfg = captured["quantization"]
        assert captured["backend"] is kwargs["backend"]
        assert captured["kernel"] is None
        assert not hasattr(qcfg, "kernel")
        assert qcfg._backend_config == kwargs["backend"]
        policy = resolve_kernel_config(qcfg)
        assert policy.cpu_pack_workers == 2
    else:
        assert captured["backend"] is BACKEND.MARLIN
        policy = captured["kernel"]
    assert policy.marlin_fp32 is False


def _torch_layer(config):
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    layer = TorchLinear(
        bits=4, group_size=32, sym=True, desc_act=False,
        in_features=32, out_features=32, bias=False,
        backend=config, register_buffers=True, dtype=torch.float16,
    ).eval()
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.g_idx.zero_()
    return layer


def test_two_models_keep_settings_and_outputs_after_policy_replacement():
    first = _torch_layer(TorchConfig(streaming=True, stream_tile=16, triton_dequant=False))
    second = _torch_layer(TorchConfig(streaming=False, stream_tile=32, triton_dequant=False))
    configure_kernel(KernelConfig(torch_streaming=False, torch_stream_tile=128))
    assert first.kernel is not second.kernel
    assert first._streaming_enabled is True
    assert second._streaming_enabled is False
    assert first._stream_tile_cols == 16
    assert second._stream_tile_cols == 32
    x = torch.arange(64, dtype=torch.float16).reshape(2, 32) / 64
    # Every packed nibble is 1 with zero point 0 and scale 1.
    expected = x.float().sum(dim=-1, keepdim=True).expand(2, 32).half()
    with torch.no_grad():
        for layer in (first, second, first):
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)


def test_explicit_kernel_object_is_resolved_and_snapshotted():
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    policy = KernelConfig(torch_streaming=True, torch_stream_tile=16)
    assert resolve_kernel_config(policy) is policy
    layer = TorchLinear(
        bits=4, group_size=32, sym=True, desc_act=False,
        in_features=32, out_features=32, bias=False, kernel=policy,
    )
    policy.torch_stream_tile = 128
    assert layer.kernel.torch_stream_tile == 16
    assert layer._streaming_enabled is True


def test_awq_native_options_are_passed_to_the_op_without_global_lookup(monkeypatch):
    from gptqmodel.nn_modules.qlinear import gemm_awq

    captured = []
    monkeypatch.setattr(gemm_awq, "awq_gemm_forward", lambda *args: captured.append(args))
    policy = configs.AwqGemmConfig(fp32_accum=False, fused_splitk_reduce=False).to_kernel_config()
    configure_kernel(KernelConfig(fp32_accum=True, awq_fused_splitk_reduce=True))
    gemm_awq._awq_cuda_gemm_forward(None, None, None, None, 8, kernel=policy)
    assert captured[0][-2:] == (False, False)


def test_load_rejects_competing_quantization_controls():
    quant = QuantizeConfig(runtime=RuntimeConfig(cpu_pack_workers=2, cpu_workers=3))
    with pytest.raises(ValueError, match="Conflicting runtime"):
        GPTQModel.load("unused", quantization=quant, runtime=RuntimeConfig(cpu_pack_workers=4))
    with pytest.raises(TypeError, match="kernel="):
        GPTQModel.load("unused", quantization=quant, kernel=KernelConfig(cpu_workers=4))
    assert quant.runtime.cpu_pack_workers == 2
    assert quant.runtime.cpu_workers == 3
