# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise standalone KDA checkpoints, recurrent state, and radix replay."""

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors
from gptqmodel_torch.qwen_delta import recurrent_delta
from tests.test_standalone_llama import _worker, convert_sharded


_DEVICE = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


@pytest.mark.parametrize("device", _DEVICE)
@pytest.mark.parametrize("decay_channels", [1, 4])
def test_delta_transition_matches_affine_key_channel_update(device, decay_channels):
    generator = torch.Generator().manual_seed(427)
    q, k, v = [torch.randn(2, 3, 7, width, generator=generator).to(device) / 2 for width in (4, 4, 5)]
    log_decay = -torch.rand(2, 3, 7, decay_channels, generator=generator).to(device)
    beta = torch.rand(2, 3, 7, generator=generator).to(device) * 2
    initial = torch.randn(2, 3, 4, 5, generator=generator).to(device)
    x, state = recurrent_delta(q, k, v, log_decay, beta, initial)
    memory = initial.double()
    eye = torch.eye(k.size(-1), dtype=torch.float64, device=device)
    expected = []
    for i in range(q.size(2)):
        key, value = k[:, :, i].double().unsqueeze(-1), v[:, :, i].double().unsqueeze(-2)
        gains = beta[:, :, i, None, None].double()
        decay = log_decay[:, :, i].double().expand_as(key.squeeze(-1)).exp().diag_embed()
        memory = ((eye - gains * key @ key.mT) @ decay) @ memory + gains * key @ value
        expected.append((q[:, :, i, None].double() @ memory).squeeze(-2))
    torch.testing.assert_close(x, torch.stack(expected, dim=1).float(), atol=5e-7, rtol=5e-6)
    torch.testing.assert_close(state, memory.float(), atol=5e-7, rtol=5e-6)
    first, carry = recurrent_delta(q[:, :, :3], k[:, :, :3], v[:, :, :3], log_decay[:, :, :3], beta[:, :, :3], initial)
    last, carry = recurrent_delta(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:], log_decay[:, :, 3:], beta[:, :, 3:], carry)
    torch.testing.assert_close(torch.cat((first, last), dim=1), x, rtol=0, atol=0)
    torch.testing.assert_close(carry, state, rtol=0, atol=0)


@pytest.fixture(scope="module", params=["grouped", "full"], ids=["awq-grouped-nop", "gptq-full-rope"])
def solar_checkpoint(request, tmp_path_factory):
    from tests.test_solar_open2_local_port import tiny_model, write_tokenizer

    root = tmp_path_factory.mktemp("solar_open2")
    full = request.param == "full"
    source = root / "source"
    model = tiny_model(
        intermediate_size=64,
        moe_intermediate_size=32,
        first_k_dense_replace=1,
        gqa_layers=[1],
        use_rope=full,
        use_qk_norm=full,
        attention_bias=full,
        use_gqa_gate_bias=full,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5},
        kda_use_full_proj=full,
        kda_allow_neg_eigval=not full,
        kda_gate_lower_bound=-20.0 if full else -0.3,
        linear_attn_config={"head_dim": 8, "num_heads": 4, "num_kv_heads": 2, "short_conv_kernel_size": 3},
    ).half()
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="4KB")))
    write_tokenizer(source)
    mode = "convert_gptq_v2" if full else "convert"
    return convert_sharded(source, root / "packed", mode)


def _stream(model, ids, padding=None):
    outputs = []
    cache = None
    for start, stop in ((0, 3), (3, 4), (4, 6)):
        mask = padding[:, :stop] if padding is not None else None
        result = model(ids[:, start:stop], attention_mask=mask, cache=cache, use_cache=True)
        cache = result.cache
        outputs.append(result.logits)
    assert cache.get_seq_length() == ids.size(1)
    return torch.cat(outputs, dim=1), cache


def _assert_dispatch(model, device):
    from gptqmodel_torch.dispatch import _BatchCache

    prompts = {"seed": [1, 7, 9, 3, 4], "first": [1, 7, 9, 3, 6], "second": [1, 7, 9, 3, 8]}
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    dispatcher.submit("seed", prompts["seed"], max_new_tokens=1)
    for _ in prompts["seed"]:
        dispatcher.step()
    shared = tuple(dispatcher._prefix.values())
    assert len(shared) == 2

    # Position changes after forward. The batch cache's read lengths must
    # include the query that has just been appended before inspecting K/V.
    inspected = []
    tokens = {"first": [], "second": []}

    def capture(*, cache, **kwargs):
        output = model(cache=cache, **kwargs)
        inspected.append((cache, output))
        return output

    dispatcher.forward = capture
    for name in tokens:
        dispatcher.submit(name, prompts[name], max_new_tokens=3)
    for i in range(4):
        for name, token, _ in dispatcher.step():
            tokens[name].append(token)
        if i == 0:
            for request in dispatcher._active.values():
                assert tuple(request.pages[:2]) == shared
        for cache, output in inspected:
            for index, request in enumerate(cache.requests):
                ids = torch.tensor([request.tokens[:request.position]], device=device)
                ref = model(input_ids=ids, use_cache=True)
                torch.testing.assert_close(output.logits[index, -1], ref.logits[0, -1], atol=4e-3, rtol=8e-3)
                page = _BatchCache([request], 2, len(model.model.layers))
                for layer, block in enumerate(model.model.layers):
                    if block.linear:
                        pairs = [(page.get_conv_state(layer), ref.cache.get_conv_state(layer)),
                                 (page.get_recurrent_state(layer), ref.cache.get_recurrent_state(layer))]
                    else:
                        pairs = [(page.layers[layer].keys, ref.cache.layers[layer][0]),
                                 (page.layers[layer].values, ref.cache.layers[layer][1])]
                    for actual, expected in pairs:
                        torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=8e-3)
        inspected.clear()
    assert all(len(values) == 3 for values in tokens.values())


@pytest.mark.parametrize("device", _DEVICE)
@torch.inference_mode()
def test_solar_open2_packed_paged_and_append(solar_checkpoint, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

    actual = load_checkpoint(solar_checkpoint, device=device)
    reference = GPTQModel.load(
        str(solar_checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
    ).model.eval()
    ids = torch.tensor([[0, 0, 3, 7, 5, 9], [1, 5, 9, 8, 6, 7]], device=device)
    valid = ids.ne(0)
    expected, native = _stream(reference, ids, valid)
    result, cache = _stream(actual, ids, valid)
    torch.testing.assert_close(result[valid], expected[valid], atol=3e-3, rtol=8e-3)
    torch.testing.assert_close(cache.get_conv_state(0), native.get_conv_state(0), atol=3e-3, rtol=8e-3)
    torch.testing.assert_close(cache.get_recurrent_state(0), native.get_recurrent_state(0), atol=3e-3, rtol=8e-3)
    for target, expected in zip(cache.layers[1], (native.layers[1].keys, native.layers[1].values), strict=True):
        torch.testing.assert_close(target, expected, atol=3e-3, rtol=8e-3)
    one_pass = actual(ids, attention_mask=valid).logits
    torch.testing.assert_close(result[valid], one_pass[valid], atol=3e-3, rtol=8e-3)
    assert actual.model.layers[0].self_attn.A_log.dtype == torch.float32
    _assert_dispatch(actual, device)


@pytest.fixture(scope="module", params=[False, True], ids=["native-fused", "release-split"])
def kimi_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.native.kimi_linear.configuration_kimi_linear import KimiLinearConfig
    from gptqmodel.models.ports.native.kimi_linear.modeling_kimi_linear import KimiLinearForCausalLM

    root = tmp_path_factory.mktemp("kimi_linear")
    config = {
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"],
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8, "kv_lora_rank": 32,
        "num_experts": 4, "num_experts_per_token": 2, "num_shared_experts": 1, "moe_intermediate_size": 32,
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "max_position_embeddings": 128,
        "linear_attn_config": {"head_dim": 32, "short_conv_kernel_size": 4, "num_heads": 8,
                            "full_attn_layers": [2], "kda_layers": [1]},
    }
    torch.manual_seed(533)
    model = KimiLinearForCausalLM(KimiLinearConfig.from_dict(config)).half().eval()
    with torch.no_grad():
        model.model.layers[1].mlp.gate.e_score_correction_bias.copy_(torch.tensor([0.20, 0.08, -0.10, -0.25]))
    source = root / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="6KB")), save_original_format=False)
    if request.param:
        state = dict(checkpoint_tensors(source))
        prefix = "model.layers.0.self_attn."
        for part, convolution in zip("qkv", state.pop(prefix + "conv1d.weight").chunk(3), strict=True):
            state[prefix + f"{part}_conv1d.weight"] = convolution.contiguous().clone()
        for key in list(state):
            if ".forget_gate." in key:
                state[key.replace(".forget_gate.", ".")] = state.pop(key)
        bank = "model.layers.1.mlp.experts."
        for expert, (gate_up, down) in enumerate(zip(state.pop(bank + "gate_up_proj"), state.pop(bank + "down_proj"), strict=True)):
            gate, up = gate_up.chunk(2)
            for name, tensor in zip(("w1", "w2", "w3"), (gate, down, up), strict=True):
                state[f"model.layers.1.block_sparse_moe.experts.{expert}.{name}.weight"] = tensor.contiguous().clone()
        state = {key.replace("model.layers.1.mlp.", "model.layers.1.block_sparse_moe."): value for key, value in state.items()}
        for old in source.glob("*.safetensors*"):
            old.unlink()
        SafeTensors.save(source / "model.safetensors", state, metadata={"format": "pt"})
    (source / "config.json").write_text(json.dumps(config))
    destination = root / "packed"
    _worker("convert" if request.param else "convert_gptq_v2", source, "cpu", destination)
    return destination, request.param


@pytest.mark.parametrize("device", _DEVICE)
@torch.inference_mode()
def test_kimi_linear_variants_retain_layout_and_padded_state(kimi_checkpoint, device):
    path, released = kimi_checkpoint
    model = load_checkpoint(path, device=device)
    assert model.config["kimi_release_layout"] is released
    router = model.model.layers[1].mlp
    logits = torch.tensor([[0.1, 0.2, 0.4, -0.6]], device=device)
    scores = logits.sigmoid()
    corrected = scores + router.gate.e_score_correction_bias
    selected = corrected.topk(2, sorted=False).indices
    weights = (corrected if released else scores).gather(1, selected)
    expected = weights / weights.sum(-1, keepdim=True) * 2.446
    actual, indices = router.route(logits)
    torch.testing.assert_close(indices, selected, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    ids = torch.tensor([[3, 0, 5, 0, 7, 9], [0, 4, 6, 0, 8, 0]], device=device)
    valid = ids.ne(0)
    streamed, cache = _stream(model, ids, valid)
    expected = model(ids, attention_mask=valid, use_cache=True)
    torch.testing.assert_close(streamed[valid], expected.logits[valid], atol=3e-3, rtol=8e-3)
    torch.testing.assert_close(cache.get_recurrent_state(0), expected.cache.get_recurrent_state(0), atol=3e-3, rtol=8e-3)
    assert tuple(cache.layers[1][0].shape) == (2, 1, 6, 32)
    assert tuple(cache.layers[1][1].shape) == (2, 1, 6, 8)
    if released:
        for row, valid_row in enumerate(valid):
            unpadded = model(ids[row, valid_row][None], use_cache=True)
            torch.testing.assert_close(streamed[row, valid_row], unpadded.logits[0], atol=3e-3, rtol=8e-3)
            for get_state in ("get_conv_state", "get_recurrent_state"):
                full = getattr(cache, get_state)(0)[row]
                compact = getattr(unpadded.cache, get_state)(0)[0]
                torch.testing.assert_close(full, compact, atol=3e-3, rtol=8e-3)
    _assert_dispatch(model, device)
