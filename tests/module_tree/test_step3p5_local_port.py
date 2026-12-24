# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Definition, module-plan, and checkpoint-boundary contracts for Step-3.5."""

import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step3p5 import Step3p5QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.weight_loader.translate import CheckpointTranslator
from gptqmodel_torch.runtime.conversion_mapping import get_checkpoint_conversion_mapping
from tests.test_step3p5_local_port import released_state_dict, tiny_model


MTP_KEYS = tuple(
    f"model.layers.{layer}.{suffix}"
    for layer in (45, 46, 47)
    for suffix in (
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.g_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "transformer.shared_head.norm.weight",
        "transformer.shared_head.output.weight",
    )
)


def test_registration_loader_and_definition_metadata():
    assert MODEL_MAP["step3p5"] is Step3p5QModel
    assert {key for key, value in MODEL_MAP.items() if value is Step3p5QModel} == {"step3p5"}
    assert isinstance(Step3p5QModel.loader, LocalModelLoader)
    assert Step3p5QModel.loader.config_class == (
        "gptqmodel.models.ports.step3p5.configuration_step3p5.Step3p5Config"
    )
    assert Step3p5QModel.loader.model_class == (
        "gptqmodel.models.ports.step3p5.modeling_step3p5.Step3p5ForCausalLM"
    )
    assert Step3p5QModel.loader.checkpoint_key_for_load is Step3p5QModel.checkpoint_key_for_load
    assert Step3p5QModel.dynamic_expert_index == "experts"
    assert Step3p5QModel.pre_lm_head_norm_module == "model.norm"
    assert Step3p5QModel.fusable is None
    assert Step3p5QModel.layer_modules_strict is False


def test_live_defused_owners_and_module_plan_flags():
    model = tiny_model()
    assert _convert_model_with_defuser(Step3p5QModel, model, cleanup_original=False)
    wrapper = Step3p5QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = {
        name
        for block in wrapper.simple_layer_modules(model.config, None)
        for name in block
    }

    quantized_count = 0
    for layer in model.model.layers:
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
    assert quantized_count == 64

    for layer_index, layer in enumerate(model.model.layers):
        for parameter_name, _ in layer.named_parameters():
            owner = parameter_name
            spec = plan.find(owner)
            if spec is None and "." in owner:
                owner = owner.rsplit(".", 1)[0]
                spec = plan.find(owner)
            assert spec is not None, f"model.layers.{layer_index}.{parameter_name}"
            assert spec.quantize or "!" in spec.flags

    for norm_name in (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        spec = plan.find(norm_name)
        assert spec is not None and not spec.quantize and "!" in spec.flags

    router = plan.find("mlp.router")
    router_bias = plan.find("mlp.router_bias")
    assert router is not None and not router.quantize and "!" in router.flags
    assert router_bias is not None and not router_bias.quantize and "!" in router_bias.flags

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
    model = tiny_model()
    runtime = set(model.state_dict())
    released = released_state_dict(model)
    for source, tensor in released.items():
        mapped = Step3p5QModel.checkpoint_key_for_load(source)
        assert mapped in runtime, source
        assert Step3p5QModel.checkpoint_key_for_load(mapped) == mapped
        assert tensor.shape is not None

    mapping = get_checkpoint_conversion_mapping("step3p5")
    assert CheckpointTranslator.convert_hf_checkpoint_key(
        "model.layers.0.self_attn.q.weight", mapping, to_runtime=True
    ) == "model.layers.0.self_attn.q_proj.weight"
    assert CheckpointTranslator.convert_hf_checkpoint_key(
        "model.layers.3.mlp.router.weight", mapping, to_runtime=True
    ) == "model.layers.3.moe.gate.weight"
    assert CheckpointTranslator.convert_hf_checkpoint_key(
        "model.layers.3.mlp.experts.down", mapping, to_runtime=True
    ) == "model.layers.3.moe.down_proj.weight"
    assert CheckpointTranslator.convert_hf_checkpoint_key(
        "model.token_embedding.weight", mapping, to_runtime=True
    ) == "model.embed_tokens.weight"

    for key in MTP_KEYS:
        assert Step3p5QModel.checkpoint_key_for_load(key) == key
        assert CheckpointTranslator.convert_hf_checkpoint_key(
            key, mapping, to_runtime=True
        ) == key
    for suffix in (
        "moe.gate.weight",
        "moe.router_bias",
        "moe.gate_proj.weight",
        "share_expert.gate_proj.weight",
        "mlp.gate_proj.weight",
    ):
        key = f"model.layers.45.{suffix}"
        assert Step3p5QModel.checkpoint_key_for_load(key) == key


def test_awq_declares_no_folds_and_keeps_plain_quantization_path():
    model = tiny_model()
    assert _convert_model_with_defuser(Step3p5QModel, model, cleanup_original=False)
    wrapper = Step3p5QModel(
        model=model,
        quantized=False,
        quantize_config=AWQConfig(device="cpu", group_size=16, offload_to_disk=False),
    )
    for layer in model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []

    # A dense and an MoE layer are both represented in the module plan, and
    # every supported projection is quantized plainly while router/bias/norms
    # remain outside quantization.
    plan = wrapper.module_plan()
    assert plan.find("mlp.gate").quantize
    assert plan.find("mlp.experts.0.gate").quantize
    assert not plan.find("mlp.router").quantize
    assert not plan.find("mlp.router_bias").quantize
    assert not plan.find("self_attn.q_norm").quantize
