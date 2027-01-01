# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from native_parity_naming import load_oracle_state
from safetensors import safe_open
from safetensors.torch import save_file
from test_language_variants_local_port import VARIANTS, tiny_config
from test_llama_local_port import save_tokenizer
from transformers import AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from gptqmodel.weight_loader.plan import execute


def _release_checkpoint(path, family):
    config = tiny_config(family)
    fused_gqa = family in {"param2moe", "sarvam_moe"}
    if fused_gqa:
        config.attention_bias = True
    config.num_hidden_layers = 2
    config.max_position_embeddings = 64
    if hasattr(config, "n_routed_experts"):
        config.n_routed_experts = 2
        config.num_experts_per_tok = 2
        config.first_k_dense_replace = 1
        config.moe_intermediate_size = 32
    config.intermediate_size = 64
    if family == "sarvam_mla":
        config.qk_nope_head_dim = 16
        config.qk_rope_head_dim = 16
        config.v_head_dim = 16
        config.kv_lora_rank = 16
    config.save_pretrained(path)
    definition = MODEL_MAP[family]
    native_config = definition.loader.load_config(path)
    torch.manual_seed(12)
    model = definition.loader.build(native_config, attn_implementation="eager").eval()
    if fused_gqa:
        # Exercise the released fused QKV weights and biases, expert projections,
        # and router names using the independent Transformers exporter.
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.q.bias.fill_(0.125)
                layer.self_attn.k.bias.fill_(-0.25)
                layer.self_attn.v.bias.fill_(0.375)
            correction = model.model.layers[1].mlp.router.e_score_correction_bias
            correction.copy_(torch.tensor([0.125, -0.25]))
        reference = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
        load_oracle_state(reference, model.state_dict())
        reference.save_pretrained(path)
        with safe_open(path / "model.safetensors", framework="pt") as checkpoint:
            assert {
                "model.layers.0.attention.query_key_value.weight",
                "model.layers.0.attention.query_key_value.bias",
                "model.layers.1.mlp.gate.weight",
                "model.layers.1.mlp.gate.expert_bias",
                "model.layers.1.mlp.experts.1.up_proj.weight",
            }.issubset(checkpoint.keys())
    if hasattr(native_config, "n_routed_experts"):
        _convert_model_with_defuser(definition, model, cleanup_original=True)
    if not fused_gqa:
        weights = {name: value.clone().contiguous() for name, value in model.state_dict().items()}
        save_file(weights, path / "model.safetensors")
    save_tokenizer(path)
    return model


@pytest.mark.parametrize("family", VARIANTS)
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_release_layout_public_quantize_pack_reload(family, recipe, tmp_path):
    src = tmp_path / "source"
    original = _release_checkpoint(src, family)
    qcfg = recipe(
        placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload'))
    )
    wrapper = GPTQModel.load(
        str(src), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    assert type(wrapper) is MODEL_MAP[family]
    # Resolve every split against the disk-backed checkpoint before packing.
    # Unequal GQA widths exercise the split sizes, and distinct bias values expose a K/V swap.
    source = wrapper.checkpoint_source
    for name, expected in original.state_dict().items():
        parent, _, leaf = name.rpartition(".")
        plan = source.translator.plan_tensor(
            parent, leaf, phase="test", kind="param", target_shape=tuple(expected.shape)
        )
        assert plan is not None, name
        torch.testing.assert_close(execute(plan, source.session), expected, rtol=0, atol=0)
    layers = original.model.layers
    targets = {
        f"model.layers.{i}.{name}"
        for i, layer in enumerate(layers)
        for name, item in layer.named_modules()
        if isinstance(item, torch.nn.Linear)
    }
    ids = torch.tensor([[3, 10, 21, 7, 3, 10, 21, 7]])
    samples = [{"input_ids": tokens, "attention_mask": torch.ones_like(tokens)} for tokens in (ids, ids.flip(-1))]
    wrapper.quantize(CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = {name for name, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    assert targets == packed
    with torch.no_grad():
        before = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(before).all()
    out = tmp_path / "packed"
    wrapper.save(str(out))
    restored = GPTQModel.load(
        str(out), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    with torch.no_grad():
        after = restored.model(ids, use_cache=False).logits
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    expected_state = wrapper.model.state_dict()
    actual_state = restored.model.state_dict()
    assert expected_state.keys() == actual_state.keys()
    for name, value in expected_state.items():
        torch.testing.assert_close(actual_state[name], value, rtol=0, atol=0)
    assert {name for name, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets


@pytest.mark.parametrize("family", VARIANTS)
def test_release_layout_direct_cpu_load(family, tmp_path):
    source = _release_checkpoint(tmp_path, family)
    wrapper = GPTQModel.load(
        str(tmp_path),
        quantization=GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=16, offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32),
        attn=EagerAttn(),
    )
    assert wrapper.checkpoint_source is None
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(wrapper.model.state_dict()[name], expected, atol=0, rtol=0)
