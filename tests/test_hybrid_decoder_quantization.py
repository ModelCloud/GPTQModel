# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public float checkpoint -> PTQ -> packed checkpoint round trips."""

import json

import pytest
import torch
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


DECODERS = {
    "bamba": {"attn_layer_indices": [1], "mamba_n_heads": 8, "mamba_d_head": 8, "mamba_d_state": 8,
              "mamba_chunk_size": 4},
    "bitnet": {},
    "bitnet_online": {},
    "diffllama": {},
    "mamba": {"state_size": 8, "time_step_rank": 16},
    "mamba2": {"num_heads": 8, "n_groups": 2, "head_dim": 8, "chunk_size": 4, "state_size": 8},
    "rwkv": {},
    "recurrent_gemma": {"block_types": ["recurrent", "attention"]},
    "reformer": {"is_decoder": True, "attn_layers": ["local", "lsh"], "axial_pos_embds": False, "attention_head_size": 8,
                 "feed_forward_size": 64, "local_attn_chunk_length": 4, "lsh_attn_chunk_length": 4,
                 "num_hashes": 2, "num_buckets": 4, "hash_seed": 17},
    "xlstm": {"hidden_size": 64, "embedding_dim": 64, "num_blocks": 2, "num_heads": 4, "qk_dim_factor": 1.0,
              "v_dim_factor": 1.0, "ffn_round_up_to_multiple_of": 16},
}


@pytest.mark.parametrize("family", sorted(DECODERS))
@pytest.mark.parametrize("recipe", [AWQConfig, GPTQConfig])
def test_hybrid_decoder_public_float_quantization_and_packed_reload(tmp_path, family, recipe):
    args = {"hidden_size": 32, "vocab_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "max_position_embeddings": 64,
            "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, **DECODERS[family]}
    source_type = "bitnet" if family == "bitnet_online" else family
    config = AutoConfig.for_model(source_type, **args)
    torch.manual_seed(729)
    oracle = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval().half()
    source = tmp_path / "original"
    oracle.save_pretrained(source)
    save_tokenizer(source)
    if family == "bitnet_online":
        path = source / "config.json"
        metadata = json.loads(path.read_text())
        metadata["quantization_config"] = {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                           "quantization_mode": "online"}
        path.write_text(json.dumps(metadata))
        oracle = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float16, attn_implementation="eager").eval()
    quant = recipe(placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(source), quantization=quant, dtypes=DtypeConfig(compute=torch.float16),
                             backend=BACKEND.TORCH, attn=EagerAttn())
    assert type(wrapper) is MODEL_MAP[source_type]
    ids = torch.tensor([[3, 7, 8, 11, 5, 13, 9, 2]])
    with torch.inference_mode():
        torch.testing.assert_close(wrapper.model(ids, use_cache=False).logits, oracle(ids, use_cache=False).logits,
                                   rtol=0.01, atol=0.002)
    samples = [{"input_ids": sample} for sample in (ids, ids.flip(-1))] * 2
    wrapper.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    packed = {n for n, layer in wrapper.model.named_modules() if isinstance(layer, BaseQuantLinear)}
    # Stabilizing time-step and exponential gate projections retain source precision.
    dense_gates = {"dt_proj", "igate_preact", "fgate_preact", "ifgate_preact"}
    expected_targets = {
        name for name, layer in oracle.named_modules()
        if isinstance(layer, torch.nn.Linear) and (".layers." in name or ".blocks." in name)
        and name.rsplit(".", 1)[-1] not in dense_gates
    }
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    definition = MODEL_MAP[source_type]
    convert = getattr(definition, "checkpoint_key_for_load", None)
    released = [f"{target}.weight" for target in expected_targets]
    if convert is not None:
        released = [convert(name) for name in released]
    expected_targets = {
        name.removesuffix(".weight") for name in runtime_checkpoint_key_map(wrapper.model, released).values()
    }
    assert packed == expected_targets
    destination = tmp_path / "packed"
    wrapper.save(str(destination))
    backend = BACKEND.AWQ_TORCH if recipe is AWQConfig else BACKEND.TORCH
    restored = GPTQModel.load(str(destination), backend=backend, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16),
                              attn=EagerAttn())
    assert packed == {n for n, layer in restored.model.named_modules() if isinstance(layer, BaseQuantLinear)}
    with torch.inference_mode():
        expected = wrapper.model(ids, use_cache=True)
        actual = restored.model(ids, use_cache=True)
        assert expected.logits.isfinite().all()
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        cache_name = "state" if family == "rwkv" else "cache"
        expected_step = wrapper.model(ids[:, -1:], **{cache_name: expected[cache_name]})
        actual_step = restored.model(ids[:, -1:], **{cache_name: actual[cache_name]})
        torch.testing.assert_close(actual_step.logits, expected_step.logits, rtol=0, atol=0)
