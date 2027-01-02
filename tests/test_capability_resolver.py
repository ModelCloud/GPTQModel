# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

from gptqmodel import (
    ATTN,
    ATTN_TRAIT,
    METHOD_FEATURE,
    METHOD_TRAIT,
    AWQConfig,
    Flash4Attn,
    GPTQConfig,
    GPTQModel,
    IterativeGPTQConfig,
    KVCacheConfig,
    RTNConfig,
)
from gptqmodel.models._const import DEVICE
from gptqmodel.models.attn_support import ATTN_REGISTRY, AttnTarget
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import METHOD


def test_method_inventory():
    assert GPTQModel.list_methods() == list(METHOD)
    for method in METHOD:
        caps = GPTQModel.method_capabilities(method)
        assert caps.recipe._METHOD == method
        assert caps.constraints.formats and caps.constraints.bits
        assert caps.supports_feature(METHOD_FEATURE.QUANTIZE) != caps.recipe._LOAD_ONLY
    assert METHOD.FP8 not in GPTQModel.list_methods(supports=[METHOD_FEATURE.QUANTIZE])
    assert GPTQModel.method_capabilities(RTNConfig()).has_trait(METHOD_TRAIT.WEIGHT_ONLY)
    assert not GPTQModel.method_capabilities(METHOD.GPTQ).has_trait(METHOD_TRAIT.WEIGHT_ONLY)


def test_attn_registry_boundaries():
    assert set(ATTN_REGISTRY) == set(ATTN)
    assert GPTQModel.attn_capabilities(Flash4Attn()).has_trait(ATTN_TRAIT.FLASH)
    for backend, majors in [(ATTN.FLASH2, {8, 9, 10}), (ATTN.FLASH3, {9}), (ATTN.FLASH4, {9, 10})]:
        for major in range(7, 11):
            target = AttnTarget(DEVICE.CUDA, (major, 0), torch.float16, 128)
            assert (target.incompatibility(backend) is None) == (major in majors)


@pytest.mark.parametrize("name", ["quant", "quantize_config", "quantize"])
def test_single_recipe_keyword(name):
    assert "quantization" in inspect.signature(GPTQModel.load).parameters
    with pytest.raises(TypeError, match=name):
        GPTQModel.load("unused", **{name: None})
    with pytest.raises(TypeError, match="quantization"):
        GPTQModel.compatibility("llama", **{name: None})


@pytest.mark.parametrize("recipe,expected", [
    (GPTQConfig, TorchLinear), (RTNConfig, TorchLinear), (AWQConfig, AwqTorchLinear), (dict, TorchLinear),
])
def test_configured_selection(recipe, expected):
    config = recipe(bits=4, group_size=128)
    report = GPTQModel.compatibility("llama", backend="torch", device="cpu", dtype=torch.float16,
                                    quantization=config, kv=KVCacheConfig())
    assert report.compatible, report.explain()
    assert report.selected_kernel is expected
    assert not report.recommendations
    assert GPTQModel.compatibility("llama", quantization=config, bits=3).issues[0].component == "quantization"


def test_independent_policy_errors():
    result = GPTQModel.compatibility("llama", quantization="invalid", kv={}, attn=Flash4Attn(), device="cpu")
    assert {i.component for i in result.issues} == {"quantization", "attn", "kv"}
    assert result.selected_kernel is None and result.recommendations


@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA or ROCm"))])
def test_selected_kernel_executes_against_dense_sum(device, rows):
    report = GPTQModel.compatibility("llama", quantization=GPTQConfig(bits=4, group_size=128),
                                    backend="torch", device=device, dtype=torch.float16)
    assert report.compatible, report.explain()
    layer = report.selected_kernel(4, 128, False, True, 128, 128, compile=False).half().to(device).eval()
    layer.qweight.fill_(0x22222222)
    layer.qzeros.fill_(0x11111111)
    layer.scales.fill_(0.125)
    x = torch.randn(rows, 128, dtype=torch.float16, device=device)
    with torch.inference_mode():
        actual = layer(x)
    torch.testing.assert_close(actual.float(), x.float().sum(1, keepdim=True).expand_as(actual) / 8,
                               atol=0.003, rtol=0.002)


def test_missing_ordinal_is_rejected_before_selection():
    result = GPTQModel.compatibility("llama", device=f"cuda:{torch.cuda.device_count()}", backend="torch")
    assert result.selected_kernel is None
    assert result.issues[0].component == "device"


def test_awq_default_reader_and_invalid_format():
    report = GPTQModel.compatibility("llama", method="awq", backend="torch", device="cpu")
    assert report.selected_kernel is AwqTorchLinear
    invalid = GPTQModel.compatibility("llama", method="awq", format="gptq")
    assert invalid.issues[0].component == "quantization"


def test_solver_constraints_apply_before_export_kernel_selection():
    # GPTQ can read two-bit weights, but ADMM-Q cannot produce them.
    report = GPTQModel.compatibility("llama", method=METHOD.ADMMQ, bits=2, device="cpu")
    assert report.selected_kernel is None
    assert report.issues[0].component == "quantization"
    assert "bits" in report.issues[0].reason


@pytest.mark.parametrize("device", [DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, "xpu:0", "mps", DEVICE.MPS,
                                    DEVICE.NPU, DEVICE.XLA, ["cpu", "cuda"]])
def test_unavailable_accelerator_blocks_kernel_selection(monkeypatch, device):
    from gptqmodel.utils import torch as torch_utils

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch_utils, "HAS_NPU", False)
    monkeypatch.setattr(torch_utils, "HAS_XLA", False)

    report = GPTQModel.compatibility("llama", device=device, backend="torch")
    assert report.selected_kernel is None
    assert [issue.component for issue in report.issues] == ["device"]


def test_mps_ordinal_outside_visible_range(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    report = GPTQModel.compatibility("llama", device="mps:1", backend="torch")
    assert report.selected_kernel is None
    assert report.issues[0].component == "device"


@pytest.mark.parametrize("per_layer", [False, True])
def test_iterative_storage_validation_precedes_kernel_selection(per_layer):
    option = IterativeGPTQConfig()
    dynamic = {".*q_proj": {"sym": False}}
    if per_layer:
        dynamic[".*k_proj"] = {"iterative": option}
    recipe = GPTQConfig(bits=4, iterative=None if per_layer else option, dynamic=dynamic)
    report = GPTQModel.compatibility("llama", quantization=recipe, backend="torch", device="cpu")
    assert report.selected_kernel is None
    assert report.issues[0].component == "quantization"
    assert "dynamic sym overrides" in report.issues[0].reason


def test_iterative_mirror_compatibility_preserves_initialization():
    recipe = GPTQConfig(bits=4, iterative=IterativeGPTQConfig(mode="mirror"))
    report = GPTQModel.compatibility("llama", quantization=recipe, backend="torch", device="cpu")
    assert report.compatible, report.explain()
    assert report.selected_kernel is TorchLinear
    assert recipe.sym and not recipe.iterative_gptq_storage_config().sym


@pytest.mark.parametrize("rate", [2.5, 3.5])
def test_fitq_compatibility_preserves_code_rate(monkeypatch, rate):
    from gptqmodel import FITQConfig
    from gptqmodel.utils import importer

    seen = []
    validate = importer.validate_quant_linear

    def record_validation(kernel, **kwargs):
        seen.append(kwargs["bits"])
        return validate(kernel, **kwargs)

    monkeypatch.setattr(importer, "validate_quant_linear", record_validation)
    direct = GPTQModel.compatibility("llama", method="fitq", bits=rate, device="cpu")
    recipe = GPTQModel.compatibility("llama", quantization=FITQConfig(bits=rate), device="cpu")
    assert direct.compatible and recipe.compatible
    assert direct.kernel is recipe.kernel
    assert set(seen) == {rate}


def test_fitq_compatibility_rejects_unknown_code_rate():
    report = GPTQModel.compatibility("llama", method="fitq", bits=2.75, device="cpu")
    assert report.kernel is None
    assert report.issues[0].component == "quantization"


@pytest.mark.parametrize("abstract", ["cuda", DEVICE.CUDA])
def test_compatibility_rejects_ambiguous_gpu_pool(monkeypatch, abstract):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    result = GPTQModel.compatibility("llama", device=[abstract, "cuda:0"], backend="torch")
    assert result.selected_kernel is None
    assert result.issues[0].component == "device"
    assert "cannot mix concrete" in result.issues[0].reason


def test_clipseg_vision_capabilities():
    from gptqmodel import capabilities as caps

    assert "clipseg_vision_model" in GPTQModel.list_models(traits=[caps.TRAIT.VISION], supports=caps.SDPA)


def test_xclip_vision_capabilities():
    from gptqmodel import capabilities as caps

    assert "xclip_vision_model" in GPTQModel.list_models(traits=[caps.TRAIT.VIDEO], supports=caps.SDPA)


def test_mobilebert_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "mobilebert" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


def test_convbert_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "convbert" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


def test_albert_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "albert" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


def test_deberta_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "deberta" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.EAGER)


def test_deberta_v2_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "deberta-v2" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.EAGER)


def test_nystromformer_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "nystromformer" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.EAGER)


def test_distilbert_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "distilbert" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


def test_clipseg_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "clipseg_text_model" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


def test_xclip_text_capabilities():
    from gptqmodel import capabilities as caps

    assert "xclip_text_model" in GPTQModel.list_models(traits=[caps.TRAIT.TEXT], supports=caps.SDPA)


@pytest.mark.parametrize("family, prefix", [("siglip", "Siglip"), ("siglip2", "Siglip2")])
def test_siglip_classifier_capabilities(family, prefix):
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.native.siglip.configuration_siglip import SiglipConfig
    from gptqmodel.models.ports.native.siglip2.configuration_siglip2 import Siglip2Config

    config_type = Siglip2Config if family == "siglip2" else SiglipConfig
    architecture = f"{prefix}ForImageClassification"
    definition = select_model_definition(family, config_type(architectures=[architecture]))
    assert definition.loader.model_class.endswith(f".{architecture}")
    capabilities = caps.capabilities_for(definition, family)
    assert capabilities.traits == {caps.TRAIT.VISION}
    assert capabilities.permits(ATTN.SDPA)
    assert capabilities.supports.isdisjoint(caps.TRANSFORMS)


@pytest.mark.parametrize("family, architecture", [("convnext", "ConvNextBackbone"), ("convnextv2", "ConvNextV2Backbone")])
def test_convnext_backbone_capabilities(family, architecture):
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.convnext.configuration import ConvNextConfig, ConvNextV2Config

    config_cls = ConvNextConfig if family == "convnext" else ConvNextV2Config
    definition = select_model_definition(family, config_cls(architectures=[architecture]))
    assert definition.loader.model_class.endswith(f".{architecture}")
    capabilities = caps.capabilities_for(definition, family)
    assert capabilities.traits == {caps.TRAIT.VISION}
    assert not capabilities.supports


def test_dinov3_vit_backbone_capabilities():
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.dinov3_vit.configuration import DINOv3ViTConfig

    config = DINOv3ViTConfig(architectures=["DINOv3ViTBackbone"])
    definition = select_model_definition(config.model_type, config)
    assert definition.loader.model_class.endswith(".DINOv3ViTBackbone")
    assert caps.capabilities_for(definition, config.model_type).permits(ATTN.SDPA)


def test_florence2_feature_capabilities():
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.florence2 import Florence2Config

    config = Florence2Config(architectures=["Florence2Model"])
    definition = select_model_definition(config.model_type, config)
    assert definition.loader.model_class.endswith(".Florence2Model")
    assert caps.capabilities_for(definition, config.model_type).permits(ATTN.SDPA)


def test_t5_sequence_classification_capabilities():
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.t5.configuration import T5Config

    config = T5Config(architectures=["T5ForSequenceClassification"])
    definition = select_model_definition("t5", config)
    assert definition.loader.model_class.endswith(".T5ForSequenceClassification")
    assert caps.capabilities_for(definition, "t5").permits(ATTN.SDPA)


@pytest.mark.parametrize("architecture", [
    "ElectraModel", "ElectraForMaskedLM", "ElectraForSequenceClassification", "ElectraForTokenClassification",
    "ElectraForQuestionAnswering", "ElectraForMultipleChoice",
])
def test_electra_encoder_capabilities(architecture):
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.bert_decoders.configuration import ElectraConfig

    definition = select_model_definition("electra", ElectraConfig(architectures=[architecture]))
    assert definition.loader.model_class.endswith("." + architecture)
    capabilities = caps.capabilities_for(definition, "electra")
    assert capabilities.traits == {caps.TRAIT.TEXT}
    assert capabilities.permits(ATTN.SDPA)


def test_t5_encoder_capabilities():
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.t5.configuration import T5Config

    config = T5Config(architectures=["T5EncoderModel"])
    definition = select_model_definition("t5", config)
    assert definition.loader.model_class.endswith(".T5EncoderModel")
    capabilities = caps.capabilities_for(definition, "t5")
    assert capabilities.traits == {caps.TRAIT.TEXT}
    assert capabilities.permits(ATTN.SDPA)


@pytest.mark.parametrize("architecture", ["BioGptForSequenceClassification", "BioGptForTokenClassification"])
def test_biogpt_classification_capabilities(architecture):
    from gptqmodel import capabilities as caps
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.biogpt import BioGptConfig

    config = BioGptConfig(architectures=[architecture])
    definition = select_model_definition("biogpt", config)
    assert definition.loader.model_class.endswith(f".{architecture}")
    assert caps.capabilities_for(definition, "biogpt").permits(ATTN.SDPA)
