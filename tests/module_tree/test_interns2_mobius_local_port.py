# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Definition, module-plan and AWQ policy for the Intern-S2-Mobius port."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.loop_processor import CalibrationConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.interns2_mobius import InternS2MobiusQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.interns2_mobius import (
    InternS2MobiusConfig,
    InternS2MobiusForCausalLM,
    InternS2MobiusForConditionalGeneration,
    InternS2MobiusVisionModel,
)
from gptqmodel.models.ports.interns2_mobius.checkpoint_keys import checkpoint_key_for_load
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import MODALITY


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cleanroom" / "interns2_mobius"

QUANTIZED_LEAVES = {
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.out",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate",
    "mlp.shared_expert.up",
    "mlp.shared_expert.down",
}
NONQUANTIZED_LEAVES = {
    "self_attn.q_norm",
    "self_attn.k_norm",
    "linear_attn.norm",
    "linear_attn.conv1d",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "mlp.shared_expert_gate",
    "input_layernorm",
    "post_attn_layernorm",
    "router",
    "experts",
    "patch_embedding",
    "position_embedding",
    "blocks",
    "merger",
}


def _tiny_model():
    config = InternS2MobiusConfig.from_dict(
        json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    )
    for current in (config, config.text_config, config.vision_config):
        current._attn_implementation = "eager"
    model = InternS2MobiusForConditionalGeneration(config).eval()
    model.load_state_dict(
        {
            checkpoint_key_for_load(key): value
            for key, value in load_file(FIXTURES / "weights.safetensors").items()
        },
        strict=True,
    )
    return model


def _wrapper(model, monkeypatch):
    monkeypatch.setattr(InternS2MobiusQModel, "require_load_processor", False)
    return InternS2MobiusQModel(model=model, quantized=False, quantize_config=None)


def test_registration_loader_policy_and_metadata():
    assert MODEL_MAP["interns2_mobius"] is InternS2MobiusQModel
    assert {key for key, value in MODEL_MAP.items() if value is InternS2MobiusQModel} == {
        "interns2_mobius"
    }
    loader = InternS2MobiusQModel.loader
    assert isinstance(loader, LocalModelLoader)
    assert loader.config_class == (
        "gptqmodel.models.ports.interns2_mobius.configuration_interns2_mobius."
        "InternS2MobiusConfig"
    )
    assert loader.model_class == (
        "gptqmodel.models.ports.interns2_mobius.modeling_interns2_mobius."
        "InternS2MobiusForConditionalGeneration"
    )
    assert loader.processor_class == (
        "gptqmodel.models.ports.interns2_mobius.processing_interns2_mobius."
        "InternS2MobiusProcessor"
    )
    assert loader.tokenizer_class == (
        "gptqmodel.models.ports.interns2_mobius.tokenization_interns2_mobius."
        "InternS1Tokenizer"
    )
    assert InternS2MobiusQModel.checkpoint_key_for_load is checkpoint_key_for_load
    assert InternS2MobiusQModel.checkpoint_key_for_lazy_load is checkpoint_key_for_load
    assert InternS2MobiusQModel.lazy_checkpoint_aliases == ()
    assert InternS2MobiusQModel.fusable is None
    assert InternS2MobiusQModel.replay_outer_kwargs == ()
    with pytest.raises(ValueError):
        require_fusable_config(InternS2MobiusQModel, "interns2_mobius")
    assert InternS2MobiusQModel.out_of_model_tensors == {"prefixes": ["mtp"]}
    assert InternS2MobiusQModel.pre_lm_head_norm_module == [
        "model.language_model.norm",
        "model.norm",
    ]
    assert InternS2MobiusQModel.rotary_embedding == "model.language_model.rotary_emb"
    assert InternS2MobiusQModel.layer_modules_strict is False
    assert InternS2MobiusQModel.awq_hand_declared_folds is True
    assert InternS2MobiusQModel.require_load_processor is True
    assert InternS2MobiusQModel.modality == [
        MODALITY.TEXT,
        MODALITY.IMAGE_TO_TEXT,
        MODALITY.VIDEO_TO_TEXT,
    ]
    assert InternS2MobiusQModel.extract_layers_node() == [
        "model.language_model.layers",
        "model.layers",
    ]
    assert InternS2MobiusQModel.awq_fold_declarations(object(), None) == ()


def test_module_node_identities_and_embedding_replacement():
    model = _tiny_model()
    query = model.model.language_model.layers[3].self_attn.q
    assert (query.node_name, query.node_path) == ("q", ".text.layer.3.self_attn.q")
    vision_qkv = model.model.visual.blocks[0].self_attn.fused_qkv
    assert (vision_qkv.node_name, vision_qkv.node_path) == (
        "fused_qkv",
        ".vision.layer.0.self_attn.fused_qkv",
    )
    for path, module in model.named_modules():
        expected_name = path.rsplit(".", 1)[-1] if path else "model"
        assert module.node_name == expected_name, path
        assert module.node_path.startswith("."), path

    replacement = torch.nn.Embedding(80, 32)
    model.set_input_embeddings(replacement)
    assert (
        model.model.language_model.token_embedding.node_name,
        model.model.language_model.token_embedding.node_path,
    ) == ("token_embedding", ".text.token_embedding")

    config = InternS2MobiusConfig.from_dict(
        json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    )
    causal = InternS2MobiusForCausalLM(config.text_config)
    assert (
        causal.model.layers[3].self_attn.q.node_name,
        causal.model.layers[3].self_attn.q.node_path,
    ) == ("q", ".text.layer.3.self_attn.q")
    causal.set_input_embeddings(torch.nn.Embedding(80, 32))
    assert causal.model.token_embedding.node_path == ".text.token_embedding"

    vision = InternS2MobiusVisionModel(config.vision_config)
    assert (
        vision.blocks[0].self_attn.fused_qkv.node_name,
        vision.blocks[0].self_attn.fused_qkv.node_path,
    ) == ("fused_qkv", ".vision.layer.0.self_attn.fused_qkv")


def test_module_plan_quantizes_layer_projections_and_preserves_shared_owners(monkeypatch):
    model = _tiny_model()
    wrapper = _wrapper(model, monkeypatch)
    plan = wrapper.module_plan()
    for path in sorted(QUANTIZED_LEAVES):
        spec = plan.find(path)
        assert spec is not None, path
        assert spec.quantize and "!" not in spec.flags, path
    for path in sorted(NONQUANTIZED_LEAVES):
        spec = plan.find(path)
        assert spec is not None, path
        assert not spec.quantize and "!" in spec.flags, path
    for path in (
        "self_attn.q_proj",
        "pretend_self_attn.q",
        "linear_attn.in_proj_qkv_extra",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.extra",
        "meta_mlp.0.router",
        "visual.patch_embedding",
    ):
        assert plan.find(path) is None, path
    declared = {
        name
        for block in wrapper.simple_layer_modules(model.config, None)
        for name in block
    }
    assert QUANTIZED_LEAVES <= declared
    assert NONQUANTIZED_LEAVES.isdisjoint(declared)
    for layer in model.model.language_model.layers:
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                spec = plan.find(name)
                assert spec is not None, name
                assert spec.quantize == (name in QUANTIZED_LEAVES), name
    for bank in model.model.language_model.meta_mlp:
        assert plan.find("router") is not None and not plan.find("router").quantize
        assert plan.find("experts") is not None and not plan.find("experts").quantize
    for path in ("patch_embedding", "position_embedding", "blocks", "merger"):
        spec = plan.find(path)
        assert spec is not None and not spec.quantize and "!" in spec.flags
    assert not any(
        spec.quantize
        for spec in (
            plan.find("router"),
            plan.find("experts"),
            plan.find("blocks"),
            plan.find("merger"),
        )
    )


@pytest.mark.parametrize("batch_size", [1, 2])
def test_replay_uses_the_native_linear_attention_mask(monkeypatch, batch_size):
    model = _tiny_model()
    wrapper = _wrapper(model, monkeypatch)
    layer = model.get_decoder().layers[0]
    example = {
        "input_ids": torch.tensor([[7, 4, 2, 1], [3, 2, 7, 4]])[:batch_size],
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])[:batch_size],
    }
    captured = []
    with torch.inference_mode():
        hook = layer.register_forward_hook(
            lambda module, args, kwargs, output: captured.append((args, kwargs, output)),
            with_kwargs=True,
        )
        try:
            model(**example, use_cache=False)
        finally:
            hook.remove()
        args, kwargs, expected = captured[0]
        device = args[0].device
        wrapper.begin_input_capture_example(example, device)
        try:
            replay = wrapper.capture_layer_type_replay_kwargs(args, kwargs, device, dict(kwargs))
        finally:
            wrapper.end_input_capture_example()
        replay = wrapper.prepare_layer_replay_kwargs(layer, list(args), replay, device)
        torch.testing.assert_close(layer(*args, **replay), expected, atol=0, rtol=0)


def test_awq_plain_packing_quantizes_every_selected_linear(monkeypatch):
    model = _tiny_model()
    wrapper = _wrapper(model, monkeypatch)
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(
            placement=PlacementConfig(device="cpu"), group_size=4, fallback=None, offload=OffloadConfig(enabled=False)
        ),
        calibration=CalibrationConfig(),
        gptq_model=wrapper,
        model=model,
        calculate_w_wq_diff=False,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.log_new_row = lambda *args, **kwargs: None
    processor.apply_clip = False
    plan = wrapper.module_plan()
    changed = set()
    for index in (0, 3):
        layer = model.model.language_model.layers[index]
        original = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
        selected = {
            name: module
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear) and plan.find(name).quantize
        }
        monkeypatch.setattr(wrapper, "awq_get_modules_for_scaling", lambda *a, **k: [])
        state = processor._get_layer_state(index)
        state.layer_module = layer
        state.modules = {
            name: NamedModule(module, name, f"model.language_model.layers.{index}.{name}", index)
            for name, module in selected.items()
        }
        staged = dict(state.modules)
        features = {name: torch.ones(2, module.in_features) for name, module in selected.items()}
        monkeypatch.setattr(processor, "_layer_input_features", lambda state, f=features: f)
        processor._quantize_layer(index, state)
        assert state.quantized
        for name, module in selected.items():
            entry = staged[name]
            assert "q_scales" in entry.state and "q_zeros" in entry.state
            assert not torch.equal(module.weight, original[name + ".weight"])
            changed.add(name)
        for key, tensor in layer.state_dict().items():
            owner = key.rsplit(".", 1)[0]
            if not plan.find(owner).quantize:
                torch.testing.assert_close(tensor, original[key], atol=0, rtol=0)
    assert changed == QUANTIZED_LEAVES
