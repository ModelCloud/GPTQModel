# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public load, calibration, packing and reload paths on decoder checkpoints."""
import pytest
import torch
from safetensors.torch import load_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import AWQConfig


DECODERS = {
    "bamba": {"attn_layer_indices": [1], "mamba_n_heads": 8, "mamba_d_head": 8, "mamba_d_state": 8, "mamba_chunk_size": 4},
    "jetmoe": {"kv_channels": 8, "num_local_experts": 2, "num_experts_per_tok": 2},
    "aria_text": {"moe_num_experts": 2, "moe_topk": 2, "moe_num_shared_experts": 1},
    "doge": {"num_experts": 2, "head_dim": 8},
    "beam": {"num_experts": 2, "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1, "head_dim": 8,
             "moe_intermediate_size": 32, "layer_types": ["sliding_attention", "full_attention"],
             "mlp_layer_types": ["dense", "sparse"]},
    "biogpt": {},
    "exaone_moe": {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                   "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 4},
    "flex_olmo": {"num_experts": 2, "num_experts_per_tok": 2},
    "gpt_neox_japanese": {},
    "granitemoeshared": {"num_local_experts": 2, "num_experts_per_tok": 2, "shared_intermediate_size": 32},
    "jais2": {},
    "mamba": {"state_size": 8, "time_step_rank": 16},
    "mamba2": {"num_heads": 8, "n_groups": 2, "head_dim": 8, "chunk_size": 4, "state_size": 8},
    "mellum": {"num_local_experts": 2, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "head_dim": 8,
               "mlp_layer_types": ["dense", "sparse"], "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 4},
    "nanochat": {},
    "persimmon": {},
    "zaya": {"num_experts_per_tok": 1, "num_experts": 2, "router_hidden_size": 16, "head_dim": 8, "moe_intermediate_size": 32},
    "xglm": {"d_model": 32, "num_layers": 2, "attention_heads": 4, "ffn_dim": 64},
}


@pytest.mark.parametrize("model_type", sorted(DECODERS))
def test_released_layout_quantizes_and_reloads(model_type, tmp_path):
    options = {"hidden_size": 32, "vocab_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
               "num_attention_heads": 4, "num_key_value_heads": 4, "max_position_embeddings": 64,
               "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, **DECODERS[model_type]}
    config = AutoConfig.for_model(model_type, **options)
    torch.manual_seed(729)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval().half()
    source = tmp_path / "original"
    model.save_pretrained(source)
    save_tokenizer(source)
    config = AWQConfig(placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(source), quantization=config, dtypes=DtypeConfig(compute=torch.float16),
                             backend=BACKEND.TORCH, attn=EagerAttn())
    assert type(wrapper) is MODEL_MAP[model_type]
    if model_type == "beam":
        checkpoint = load_file(source / "model.safetensors")
        experts = wrapper.model.model.layers[1].mlp.experts
        for expert in range(2):
            for projection in ("gate", "up", "down"):
                released_name = f"model.layers.1.mlp.experts.{expert}.{projection}_proj.weight"
                live = experts.get_submodule(f"{expert}.{projection}").weight
                torch.testing.assert_close(live, checkpoint[released_name], rtol=0, atol=0)
        assert wrapper.model.model.layers[1].mlp.router.weight.dtype is torch.float32
    ids = torch.tensor([[3, 7, 8, 11, 5, 13, 9, 2]])
    with torch.inference_mode():
        torch.testing.assert_close(wrapper.model(ids, use_cache=False).logits, model(ids, use_cache=False).logits,
                                   rtol=0.01, atol=0.002)
    samples = [{"input_ids": ids}, {"input_ids": ids.flip(-1)}] * 2
    wrapper.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    packed = {name for name, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    assert packed
    destination = tmp_path / "packed"
    wrapper.save(str(destination))
    restored = GPTQModel.load(str(destination), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16),
                              attn=EagerAttn())
    assert {name for name, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == packed
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        assert logits.isfinite().all()
        torch.testing.assert_close(restored.model(ids, use_cache=False).logits, logits, rtol=0, atol=0)
