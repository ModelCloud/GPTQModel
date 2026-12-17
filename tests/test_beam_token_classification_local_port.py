# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch
import transformers as oracle
from safetensors.torch import save_file

from gptqmodel.models.ports.beam import BeamConfig, BeamForTokenClassification, beam_token_classifier_loader
from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map


def tiny_config(**kwargs):
    spec = {"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_hidden_layers": 2, "head_dim": 4, "num_experts": 4,
            "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1, "moe_intermediate_size": 8,
            "layer_types": ["sliding_attention", "full_attention"], "mlp_layer_types": ["dense", "sparse"],
            "sliding_window": 3, "num_labels": 3}
    return oracle.BeamConfig(**(spec | kwargs))


def _released_name(name):
    """Translate the port's canonical module names to the released checkpoint layout."""
    if name.startswith("model.token_embedding."):
        name = "model.embed_tokens." + name[len("model.token_embedding."):]
    for canonical, released in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"),
                                ("out", "o_proj"), ("gate", "gate_proj")):
        name = name.replace(f".self_attn.{canonical}.", f".self_attn.{released}.")
    if ".mlp.router." in name:
        name = name.replace(".mlp.router.", ".mlp.gate.")
    else:
        for canonical, released in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            name = name.replace(f".mlp.{canonical}.", f".mlp.{released}.")
    if name.endswith(".experts.fused_gate_up"):
        name = name[:-len("fused_gate_up")] + "gate_up_proj"
    elif name.endswith(".experts.down"):
        name = name[:-len("down")] + "down_proj"
    return name


def released_layout(model):
    # The Iris release stores three linears per expert; the module stacks gate and up rows.
    state = model.state_dict()
    canonical = any(name.startswith("model.token_embedding.") for name in state)
    result = {}
    for name, value in state.items():
        if canonical:
            name = _released_name(name)
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            base, projection = name.rsplit(".", 1)
            for index, expert in enumerate(value.unbind(0)):
                if projection == "gate_up_proj":
                    gate, up = expert.chunk(2, 0)
                    result[f"{base}.{index}.up_proj.weight"] = up
                    result[f"{base}.{index}.gate_proj.weight"] = gate
                else:
                    result[f"{base}.{index}.down_proj.weight"] = expert
        else:
            result[name] = value
    return result


def test_meta_safetensors_matches_all_iris_content_guard_shards():
    cfg = BeamConfig(hidden_size=3072, intermediate_size=12288, num_hidden_layers=18, num_attention_heads=32,
                     num_key_value_heads=4, num_experts=128, moe_intermediate_size=1536, num_labels=28,
                     final_logit_softcapping=None, max_position_embeddings=131072)
    with torch.device("meta"):
        model = BeamForTokenClassification(cfg)
    inventory = {name: list(v.shape) for name, v in released_layout(model).items()}
    assert len(inventory) == 6019
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Computed from the headers of all 11 safetensors shards at the revision in the NOTICE.
    assert digest == "0b0232e40fe269cabb64e91c3771b25f2c36b8194ce4d664a33b13cc47ee4717"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_real_layout_load_router_logits_token_labels_cache_and_reload(tmp_path, dtype, attention):
    torch.manual_seed(8173)
    config = tiny_config(attn_implementation=attention)
    src = oracle.BeamForTokenClassification(config).to(dtype).eval()
    # Non-unit gains, a per-head attention bias, and nontrivial router biases exercise rounding/order.
    for name, weight in src.named_parameters():
        if "norm.weight" in name or name.endswith("gate_bias"):
            weight.uniform_(-1.4, 1.4)
        else:
            weight.normal_(std=0.2)
    router = src.model.layers[1].mlp.gate.float()
    router.e_score_correction_bias.copy_(torch.tensor([-0.0033, 0.03115, 0.0113, -0.000124]))
    config.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(json.loads(config_path.read_text()) |
                                      {"auto_map": {"AutoModelForTokenClassification": "hostile.Model"}}))
    (tmp_path / "hostile.py").write_text("raise RuntimeError('unexpected remote code')")
    save_file(released_layout(src), tmp_path / "model.safetensors", metadata={"format": "pt"})

    # Both sides load from disk so nonpersistent rotary frequencies have the loader's
    # precision rather than the precision chosen by a blanket module cast.
    src = oracle.BeamForTokenClassification.from_pretrained(tmp_path, dtype=dtype, attn_implementation=attention).eval()
    ids = torch.tensor([[2, 3, 8, 4, 7], [0, 0, 4, 6, 8]])
    mask = ids.ne(0)
    positions = torch.arange(5) + torch.tensor([[4096], [8192]])
    labels = torch.tensor([[1, 2, 0, -100, 2], [-100, -100, 1, 0, 2]])
    expected = src(ids, attention_mask=mask, position_ids=positions, labels=labels, output_hidden_states=True)
    model = beam_token_classifier_loader.from_pretrained(tmp_path, dtype=dtype, attn_implementation=attention,
                                                         trust_remote_code=True).eval()
    released = src.state_dict()
    state = model.state_dict()
    mapping = runtime_checkpoint_key_map(model, released)
    assert set(mapping) == set(released)
    assert set(mapping.values()) == set(state)
    for released_key, runtime_key in mapping.items():
        torch.testing.assert_close(state[runtime_key], released[released_key], atol=0, rtol=0)
    for cycle in range(2):
        result = model(ids, attention_mask=mask, position_ids=positions, labels=labels, output_hidden_states=True)
        torch.testing.assert_close(result.logits, expected.logits)
        torch.testing.assert_close(result.loss, expected.loss)
        torch.testing.assert_close(result.hidden_states, expected.hidden_states)
        assert model(ids).loss is None
        dest = tmp_path / str(cycle)
        model.save_pretrained(dest)
        assert list(dest.glob("*.safetensors"))
        model = beam_token_classifier_loader.from_pretrained(dest, attn_implementation=attention, dtype=dtype).eval()

    sequence = ids[:1]
    first = model.model(sequence[:, :3], use_cache=True)
    tail = model.model(sequence[:, 3:], cache=first.cache, use_cache=True, output_router_logits=True)
    reference = src.model(sequence, use_cache=False, output_router_logits=True)
    torch.testing.assert_close(tail.last_hidden_state, reference.last_hidden_state[:, 3:])
    torch.testing.assert_close(tail.router_logits[0], reference.router_logits[0][3:])
    assert tail.cache.get_seq_length() == 5
