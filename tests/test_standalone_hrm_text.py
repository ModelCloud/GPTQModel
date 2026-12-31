# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent HRM-Text packed-weight, recurrence, and dispatch oracles."""

import json
from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import _checkpoint_index, _source_shapes, checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.hrm_text import StandaloneHrmText
from tests.test_standalone_beam import unpack_weights


@torch.no_grad()
def _tiny_reference():
    from transformers import HrmTextConfig, HrmTextForCausalLM

    config = HrmTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4, head_dim=8,
        num_hidden_layers=2, H_cycles=2, L_cycles=2, L_bp_cycles=[0, 2], prefix_lm=True,
        embedding_scale=2.0, attention_bias=True, mlp_bias=True, tie_word_embeddings=False,
        pad_token_id=0, eos_token_id=None,
    )
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1461)
        model = HrmTextForCausalLM(config).eval()
        model.model.z_L_init.normal_(std=0.15)
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.uniform_(-0.07, 0.07)
    return model


def _physical_weights(model):
    tensors = dict(model.state_dict())
    for stack in ("L_module", "H_module"):
        for layer in range(model.config.num_layers_per_stack):
            prefix = f"model.{stack}.layers.{layer}."
            for suffix in ("weight", "bias"):
                tensors[prefix + f"attn.gqkv_proj.{suffix}"] = torch.cat([
                    tensors.pop(prefix + f"self_attn.{part}_proj.{suffix}") for part in ("gate", "q", "k", "v")
                ])
                tensors[prefix + f"mlp.gate_up_proj.{suffix}"] = torch.cat([
                    tensors.pop(prefix + f"mlp.{part}_proj.{suffix}") for part in ("gate", "up")
                ])
                tensors[prefix + f"attn.o_proj.{suffix}"] = tensors.pop(prefix + f"self_attn.o_proj.{suffix}")
    return tensors


def _greedy(reference, prompt, types=None):
    output = reference(prompt, token_type_ids=types, use_cache=True)
    token = output.logits[:, -1].argmax(-1, keepdim=True)
    append = reference(token, cache=output.cache, use_cache=True)
    return [token.item(), append.logits[:, -1].argmax(-1).item()]


def _drain(dispatch):
    tokens = {}
    completed = []
    for _ in range(12):
        for key, token, finished in dispatch.step():
            tokens.setdefault(key, []).append(token)
            if finished:
                completed.append(key)
    assert set(completed) == tokens.keys()
    return tokens


def _causal_dispatch_trace(dispatch, prompts):
    predictions = {tuple(prompt): [] for prompt in prompts}
    starts = []
    forward = dispatch.forward

    def record(**inputs):
        output = forward(**inputs)
        requests = inputs["cache"].requests
        starts.append(tuple(request.position for request in requests))
        for row, request in enumerate(requests):
            prompt = tuple(request.tokens[:request.prompt_length])
            if request.position + 1 >= request.prompt_length:
                predictions[prompt].append(output.logits[row, -1].detach().cpu())
        return output

    dispatch.forward = record
    for index, prompt in enumerate(prompts):
        dispatch.submit(index, prompt, max_new_tokens=2)
    tokens = _drain(dispatch)
    logits = {prompt: torch.stack(scores) for prompt, scores in predictions.items()}
    return starts, logits, tokens


@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.no_grad()
def test_hrm_text_packed_logits_cache_dispatch_and_prefix(tmp_path, kind, device):
    reference = _tiny_reference()
    src = tmp_path / "dense"
    src.mkdir()
    config = reference.config.to_dict() | {
        "architectures": ["HrmTextForCausalLM"], "auto_map": {"AutoModelForCausalLM": "unused.Model"},
    }
    weights = reference.state_dict()
    if kind == "gemm":
        # The publisher uses per-stack depth plus fused physical names.
        config["num_hidden_layers"] = config.pop("num_layers_per_stack")
        weights = _physical_weights(reference)
    (src / "config.json").write_text(json.dumps(config))
    save_file(weights, src / "model.safetensors")
    packed = tmp_path / "packed"
    quantize_checkpoint(src, packed, group_size=16, checkpoint_format=kind)
    tensors = dict(checkpoint_tensors(packed))
    qweights = {key.removesuffix(".qweight") + ".weight" for key in tensors if key.endswith(".qweight")}
    from tests.test_standalone_llama import released_key_map, released_state_dict

    mapping = released_key_map(reference, dict.fromkeys(qweights))
    expected = {
        mapping[key] for key, value in reference.state_dict().items()
        if ".layers." in key and value.ndim == 2 and key in mapping
    }
    assert qweights == expected and len(expected) == 32
    for key, value in reference.state_dict().items():
        canonical = mapping.get(key)
        if canonical is None or canonical in expected:
            continue
        torch.testing.assert_close(tensors[canonical], value, atol=0, rtol=0)
    reference.load_state_dict(
        released_state_dict(reference, unpack_weights(tensors, kind, 16, torch.float32)), strict=True,
    )
    reference.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    assert model.config["layers_per_stack"] == 2 and len(model.layer_windows) == 12

    ids = torch.tensor([[1, 7, 9, 3, 18], [0, 6, 20, 14, 2]], device=device)
    token_types = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 0, 0]], device=device)
    padding = ids.ne(0).long()
    prefill = model(ids, attention_mask=padding, token_type_ids=token_types, use_cache=True)
    goal = reference(ids, attention_mask=padding, token_type_ids=token_types, use_cache=True)
    torch.testing.assert_close(prefill.logits[padding.bool()], goal.logits[padding.bool()], atol=9e-6, rtol=7e-5)
    causal = model(ids, attention_mask=padding)
    assert not torch.allclose(prefill.logits[:, 1], causal.logits[:, 1])
    assert set(prefill.cache.layers) == set(range(12))
    assert not torch.equal(prefill.cache.layers[0][0], prefill.cache.layers[2][0])

    extra = torch.tensor([[11, 43], [9, 28]], device=device)
    mask = torch.cat((padding, torch.ones_like(extra)), dim=1)
    continued = model(extra, attention_mask=mask, cache=prefill.cache, use_cache=True)
    oracle = reference(extra, attention_mask=mask, cache=goal.cache, use_cache=True)
    full = model(torch.cat((ids, extra), 1), attention_mask=mask, token_type_ids=torch.cat((token_types, extra * 0), 1))
    torch.testing.assert_close(continued.logits, oracle.logits, atol=9e-6, rtol=7e-5)
    torch.testing.assert_close(continued.logits, full.logits[:, -2:], atol=9e-6, rtol=7e-5)
    assert continued.cache.get_seq_length() == 7
    assert all(key.shape[2] == value.shape[2] == 7 for key, value in continued.cache.layers.values())
    assert expected.isdisjoint(model.state_dict())

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    prefix = ids[:1, :3]
    prefix_types = token_types[:1, :3]
    causal_prompt = ids[1:2, 1:]
    with pytest.raises(ValueError, match="token_type_ids must match"):
        dispatch.submit("bad", prefix[0].tolist(), max_new_tokens=2, processor_inputs={"token_type_ids": [1]})
    dispatch.submit("prefix", prefix[0].tolist(), max_new_tokens=2, processor_inputs={"token_type_ids": [1, 1, 1]})
    dispatch.submit("causal", causal_prompt[0].tolist(), max_new_tokens=2)
    expected_tokens = {"prefix": _greedy(reference, prefix, prefix_types), "causal": _greedy(reference, causal_prompt)}
    assert _drain(dispatch) == expected_tokens
    assert dispatch._prefix
    assert all(set(page.layers) == {(layer, part) for layer in range(12) for part in (0, 1)}
               for page in dispatch._prefix.values())

    shared_prompt = causal_prompt[0].tolist()
    prompts = (shared_prompt + [19, 23], shared_prompt + [21, 25])
    warm = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    warm.submit("prime", prompts[0], max_new_tokens=1)
    assert _drain(warm)["prime"]
    cold = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=0)), batching=BatchingConfig(max_batch_size=2))
    cold_starts, cold_logits, cold_tokens = _causal_dispatch_trace(cold, prompts)
    warm_starts, warm_logits, warm_tokens = _causal_dispatch_trace(warm, prompts)
    assert cold_starts[0] == (0, 0) and warm_starts[0] == (4, 4)
    assert warm_tokens == cold_tokens
    for index, prompt in enumerate(prompts):
        oracle = _greedy(reference, torch.tensor([prompt], device=device))
        assert warm_tokens[index] == oracle
        torch.testing.assert_close(warm_logits[tuple(prompt)], cold_logits[tuple(prompt)], atol=9e-6, rtol=7e-5)


def test_hrm_text_published_projection_inventory():
    with torch.device("meta"):
        model = StandaloneHrmText({
            "model_type": "hrm_text", "architectures": ["HrmTextForCausalLM"], "vocab_size": 65536,
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
        })
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 259 and len(projections) == 256 and len(model.layer_windows) == 128
    digest = sha256(json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()).hexdigest()
    assert digest == "34c39e9f032b80bbfeceb4fb528cc3fb6cca8604be66aa6205b815b1fcdfdc11"


def test_hrm_text_rejects_ambiguous_checkpoint_layouts(tmp_path):
    reference = _tiny_reference()
    tensors = _physical_weights(reference)
    key = "model.L_module.layers.0.self_attn.q_proj.weight"
    tensors[key] = reference.state_dict()[key]
    save_file(tensors, tmp_path / "model.safetensors")
    index = _checkpoint_index(tmp_path)
    config = reference.config.to_dict() | {
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 16, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneHrmText(config)
    with pytest.raises(ValueError, match="Conflicting projection layout"):
        model.normalize_checkpoint_index(index)
