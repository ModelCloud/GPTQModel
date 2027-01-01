# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Real-architecture module-plan coverage for Jet-Nemotron."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.jet_nemotron import JetNemotronConfig, JetNemotronForCausalLM


MODEL_TYPE = "jet_nemotron"
LAYERS_NODE = "model.layers"


def _tiny_config(**overrides):
    values = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": ["jet", "attn", "swa"],
        "efficient_attention_config": {
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 4,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 4,
                "head_dim": 8,
                "expand_v": 2.0,
            },
            "swa": {"window_size": 4},
        },
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
    }
    values.update(overrides)
    config = JetNemotronConfig(**values)
    config._attn_implementation = "eager"
    return config


def _owners(layer):
    modules = {name for name, _ in layer.named_modules() if name}
    result = []
    for tensor_path in layer.state_dict():
        parent, _, last = tensor_path.rpartition(".")
        if last in ("weight", "bias") and parent in modules:
            owner = parent
        else:
            owner = tensor_path
        result.append(owner)
    return result


def test_jet_nemotron_registration_and_plan_contract():
    definition = MODEL_MAP[MODEL_TYPE]
    assert definition.__name__ == "JetNemotronQModel"
    assert definition.extract_layers_node() == [LAYERS_NODE]
    assert definition.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(definition, MODEL_TYPE)

    config = _tiny_config()
    with torch.device("meta"):
        model = definition.loader.build(config)
    assert type(model) is JetNemotronForCausalLM
    assert len(model.model.layers) == 3

    plan = ModulePlan.from_tree(definition.module_tree)
    for path in (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "self_attn.gate",
        "self_attn.a",
        "self_attn.b",
        "self_attn.dynamic_conv1d.kernel_generator.input",
        "self_attn.dynamic_conv1d.kernel_generator.output",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ):
        spec = plan.find(path)
        assert spec is not None and spec.quantize, path
    for path in (
        "input_layernorm",
        "self_attn.norm",
        "self_attn.A_log",
        "self_attn.dt_bias",
        "post_attn_layernorm",
    ):
        spec = plan.find(path)
        assert spec is not None and not spec.quantize, path
        assert "!" in spec.flags

    for undeclared in (
        "self_attn.undeclared",
        "self_attn.q.undeclared",
        "self_attn.dynamic_conv1d.extra",
        "mlp.router",
        "model.layers.0.self_attn.extra",
    ):
        assert plan.find(undeclared) is None


def test_real_decoder_weight_owners_resolve_in_plan():
    definition = MODEL_MAP[MODEL_TYPE]
    config = _tiny_config()
    with torch.device("meta"):
        model = definition.loader.build(config)
    plan = ModulePlan.from_tree(definition.module_tree)
    quantized = {
        name.split(":", 1)[0]
        for block in definition.simple_layer_modules(
            model_config=config, quantization=SimpleNamespace(dynamic=None)
        )
        for name in block
    }
    for layer in model.model.layers:
        for owner in _owners(layer):
            spec = plan.find(owner)
            assert spec is not None, owner
            if spec.quantize:
                assert owner in quantized, owner
            else:
                assert "!" in spec.flags, (owner, spec.flags)

    jet, attn, sliding = model.model.layers
    assert type(jet.self_attn).__name__ == "JetNemotronMixer"
    assert type(attn.self_attn).__name__ == "JetNemotronAttn"
    assert type(sliding.self_attn).__name__ == "JetNemotronAttn"
    assert {name for name, _ in jet.named_children()} == {
        "input_layernorm",
        "self_attn",
        "post_attn_layernorm",
        "mlp",
    }
    assert isinstance(jet.self_attn.dynamic_conv1d.kernel_generator.input, nn.Linear)
    assert isinstance(jet.self_attn.norm, nn.Module)


def test_definition_plain_awq_policy_has_no_scale_groups():
    definition = MODEL_MAP[MODEL_TYPE]
    config = _tiny_config()
    with torch.device("meta"):
        model = definition.loader.build(config)
    layer = model.model.layers[0]
    assert definition.awq_get_modules_for_scaling(None, layer, {}, {}) == []
    assert definition.awq_fold_declarations(None, layer) == []


def test_public_plain_awq_packs_every_selected_linear_without_groups(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig

    config = _tiny_config(
        efficient_attention_config={
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 4,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 8,
                "head_dim": 4,
                "expand_v": 2.0,
            },
            "swa": {"window_size": 4},
        }
    )
    model = JetNemotronForCausalLM(config).eval()
    source = tmp_path / "source"
    model.save(source)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        [
            "Hello world user assistant system helpful text "
            + " ".join(f"t{i}" for i in range(64))
        ]
        * 4,
        trainers.BpeTrainer(
            vocab_size=64,
            special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        ),
    )
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|endoftext|>", '
        '"pad_token": "<|endoftext|>", "bos_token": null}'
    )

    wrapper = GPTQModel.load(
        str(source),
        quantization=AWQConfig(
            placement=PlacementConfig(device="cpu"), group_size=16, fallback=None, offload=OffloadConfig(enabled=False)
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    samples = [
        {"input_ids": torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]]), "attention_mask": torch.ones(1, 8, dtype=torch.long)}
        for _ in range(2)
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    selected = {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "self_attn.gate",
        "self_attn.a",
        "self_attn.b",
        "self_attn.dynamic_conv1d.kernel_generator.input",
        "self_attn.dynamic_conv1d.kernel_generator.output",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    packed = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, AwqTorchLinear)
    }
    expected = set()
    for index in range(3):
        layer_selected = set(selected)
        if index:
            layer_selected -= {
                "self_attn.gate",
                "self_attn.a",
                "self_attn.b",
                "self_attn.dynamic_conv1d.kernel_generator.input",
                "self_attn.dynamic_conv1d.kernel_generator.output",
            }
        expected |= {f"model.layers.{index}.{name}" for name in layer_selected}
    assert packed == expected
    assert wrapper.awq_get_modules_for_scaling(wrapper.model.model.layers[0], {}, {}) == []
    with torch.inference_mode():
        logits = wrapper.model(**samples[0], use_cache=False).logits
    assert torch.isfinite(logits).all()

    output = tmp_path / "packed"
    wrapper.save(str(output))
    assert list(output.glob("*.safetensors"))
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert sum(isinstance(module, AwqTorchLinear) for module in reloaded.model.modules()) == len(expected)
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(**samples[0], use_cache=False).logits,
            logits,
            atol=0,
            rtol=0,
        )
