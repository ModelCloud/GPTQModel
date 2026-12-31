# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Definition, module-plan, and checkpoint-boundary contracts for Step-3.7."""

import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step3p7 import Step3p7QModel
from gptqmodel.models.loader import (
    _checkpoint_key_converter,
    _convert_model_with_defuser,
)
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.step3p7.configuration_step3p7 import Step3p7Config
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.runtime.conversion_mapping import (
    get_checkpoint_conversion_mapping,
)
from tests.test_step3p7_local_port import (
    FIXTURES,
    RELEASE,
    RELEASED_CONFIG,
    tiny_model,
)


MTP_LAYERS = (45, 46, 47)


def test_registration_loader_and_definition_metadata():
    assert MODEL_MAP["step3p7"] is Step3p7QModel
    assert {key for key, value in MODEL_MAP.items() if value is Step3p7QModel} == {
        "step3p7"
    }
    assert isinstance(Step3p7QModel.loader, LocalModelLoader)
    assert Step3p7QModel.loader.config_class == (
        "gptqmodel.models.ports.step3p7.configuration_step3p7.Step3p7Config"
    )
    assert Step3p7QModel.loader.model_class == (
        "gptqmodel.models.ports.step3p7.modeling_step3p7."
        "Step3p7ForConditionalGeneration"
    )
    assert Step3p7QModel.loader.processor_class == (
        "gptqmodel.models.ports.step3p7.processing_step3p7.Step3p7Processor"
    )
    assert Step3p7QModel.loader.checkpoint_key_for_load is (
        Step3p7QModel.checkpoint_key_for_load
    )
    assert Step3p7QModel.dynamic_expert_index == "experts"
    assert Step3p7QModel.pre_lm_head_norm_module == "model.language_model.norm"
    assert Step3p7QModel.rotary_embedding == "model.language_model.rotary_emb"
    assert Step3p7QModel.fusable is None
    assert Step3p7QModel.layer_modules_strict is False


def test_live_defused_owners_and_module_plan_flags(tmp_path):
    model = tiny_model(tmp_path)
    assert _convert_model_with_defuser(Step3p7QModel, model, cleanup_original=False)
    wrapper = Step3p7QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = {
        name
        for block in wrapper.simple_layer_modules(model.config, None)
        for name in block
    }

    quantized_count = 0
    for layer in model.model.language_model.layers:
        for name, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            spec = plan.find(name)
            assert spec is not None, name
            expected_quantized = name not in {"mlp.router", "self_attn.gate"}
            assert spec.quantize == expected_quantized, name
            if expected_quantized:
                assert name in declared
                quantized_count += 1
            else:
                assert "!" in spec.flags
    assert quantized_count == 26

    for layer_index, layer in enumerate(model.model.language_model.layers):
        for parameter_name, _ in layer.named_parameters():
            owner = parameter_name
            spec = plan.find(owner)
            if spec is None and "." in owner:
                owner = owner.rsplit(".", 1)[0]
                spec = plan.find(owner)
            assert spec is not None, (
                f"model.language_model.layers.{layer_index}.{parameter_name}"
            )
            assert spec.quantize or "!" in spec.flags

    for norm_name in (
        "input_layernorm",
        "post_attn_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        spec = plan.find(norm_name)
        assert spec is not None and not spec.quantize and "!" in spec.flags

    router = plan.find("mlp.router")
    router_bias = plan.find("mlp.router_bias")
    assert router is not None and not router.quantize and "!" in router.flags
    assert (
        router_bias is not None
        and not router_bias.quantize
        and "!" in router_bias.flags
    )

    for path in (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        "mlp.experts.0.gate",
        "mlp.experts.0.up",
        "mlp.experts.0.down",
        "mlp.shared_experts.gate",
        "mlp.shared_experts.up",
        "mlp.shared_experts.down",
    ):
        spec = plan.find(path)
        assert spec is not None and spec.quantize, path

    assert plan.find("mlp.experts.0.router") is None
    assert plan.find("mlp.experts.99.gate") is not None
    assert plan.find("pretend_self_attn.q") is None
    assert not plan.find("self_attn.gate").quantize


def test_released_keys_map_bidirectionally_without_touching_mtp():
    config = Step3p7Config.from_dict(RELEASED_CONFIG)
    with torch.device("meta"):
        model = Step3p7QModel.loader.build(config, dtype=torch.bfloat16)
    runtime = {
        name: tuple(tensor.shape) for name, tensor in model.state_dict().items()
    }
    mapping = get_checkpoint_conversion_mapping("step3p7")
    to_runtime = _checkpoint_key_converter(
        Step3p7QModel, model, to_runtime=True
    )
    assert to_runtime("model.embed_tokens.weight") == (
        "model.language_model.token_embedding.weight"
    )
    assert to_runtime("model.layers.0.self_attn.q_proj.weight") == (
        "model.language_model.layers.0.self_attn.q.weight"
    )
    assert to_runtime("vision_model.transformer.resblocks.0.ln_1.weight") == (
        "model.vision_model.layers.0.input_layernorm.weight"
    )
    vision_split = [
        entry
        for entry in mapping
        if type(entry).__name__ == "WeightConverter"
        and entry.target_patterns
        and all(
            target.endswith(f"self_attn.{projection}.weight")
            for target, projection in zip(
                entry.target_patterns, ("q", "k", "v"), strict=True
            )
        )
    ]
    assert len(vision_split) == 1
    assert vision_split[0].operations[0].dim == 0

    for source, (_, shape) in RELEASE.items():
        if source.startswith("model.layers.45.") or source.startswith(
            "model.layers.46."
        ) or source.startswith("model.layers.47."):
            assert Step3p7QModel.checkpoint_key_for_load(source) == source
            assert to_runtime(source) == source
            assert source not in runtime
            continue

        if source.endswith(".attn.in_proj_weight"):
            assert tuple(shape) == (3 * 1536, 1536)
            layer = source.split(".")[3]
            prefix = f"model.vision_model.layers.{layer}."
            for projection in ("q", "k", "v"):
                assert runtime[f"{prefix}self_attn.{projection}.weight"] == (
                    1536,
                    1536,
                )
            continue
        if source.endswith(".attn.in_proj_bias"):
            assert tuple(shape) == (3 * 1536,)
            layer = source.split(".")[3]
            prefix = f"model.vision_model.layers.{layer}."
            for projection in ("q", "k", "v"):
                assert runtime[f"{prefix}self_attn.{projection}.bias"] == (1536,)
            continue
        mapped = to_runtime(source)
        assert mapped in runtime, source
        assert runtime[mapped] == tuple(shape), (source, mapped)


def test_fixture_keys_map_bidirectionally_without_touching_mtp(tmp_path):
    model = tiny_model(tmp_path)
    runtime = {
        name: tuple(tensor.shape) for name, tensor in model.state_dict().items()
    }
    from safetensors.torch import load_file

    fixture = load_file(str(FIXTURES / "weights.safetensors"))
    for source, tensor in fixture.items():
        mapped = Step3p7QModel.checkpoint_key_for_load(source)
        if source.endswith(".mlp.experts.gate_up_proj"):
            prefix = mapped[: -len("gate_up_proj")]
            gate = runtime[f"{prefix}gate"]
            up = runtime[f"{prefix}up"]
            assert tuple(tensor.shape) == (4, gate[1] + up[1], gate[2])
            continue
        assert mapped in runtime, source
        assert runtime[mapped] == tuple(tensor.shape), (source, mapped)


def test_awq_declares_no_folds_and_keeps_plain_quantization_path(tmp_path):
    model = tiny_model(tmp_path)
    assert _convert_model_with_defuser(Step3p7QModel, model, cleanup_original=False)
    wrapper = Step3p7QModel(
        model=model,
        quantized=False,
        quantize_config=AWQConfig(placement=PlacementConfig(device="cpu"), group_size=16, offload=OffloadConfig(enabled=False)),
    )
    for layer in model.model.language_model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []

    plan = wrapper.module_plan()
    assert plan.find("mlp.gate").quantize
    assert plan.find("mlp.experts.0.gate").quantize
    assert not plan.find("mlp.router").quantize
    assert not plan.find("mlp.router_bias").quantize
    assert not plan.find("self_attn.q_norm").quantize
