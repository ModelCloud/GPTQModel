# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_inkling2_local_port import tiny_config
from tests.test_standalone_beam import unpack_weights


def _reference(looped, media):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    settings = tiny_config()["text_config"]
    settings.update(
        num_hidden_layers=5, n_layers_per_attn_res_block=1, sliding_window_size=3, log_scaling_n_floor=3,
        moe_intermediate_size=32, eos_token_id=0, layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid"],
    )
    if looped:
        settings.update(loop_layer_index_start=1, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8)
    family = "inkling2_loop" if looped else "inkling2"
    if media:
        options = tiny_config()
        options["text_config"] = settings
        config = AutoConfig.for_model(family, **options, attn_implementation="eager")
        model = AutoModelForImageTextToText.from_config(config).eval()
    else:
        config = AutoConfig.for_model(family + "_text", **settings, attn_implementation="eager")
        model = AutoModelForCausalLM.from_config(config).eval()
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(731)
        for name, parameter in model.named_parameters():
            center = 1 if name.endswith(".scale") else 0
            parameter.copy_(torch.randn_like(parameter).clamp(-2, 2) * 0.09 + center)
    return model


def _write_source(source, model):
    source.mkdir()
    (source / "config.json").write_text(json.dumps(model.config.to_dict()), encoding="utf-8")
    SafeTensors.save(source / "model.safetensors", dict(model.state_dict()), metadata={"format": "pt"})


def _packed_dense_oracle(reference, folder, fmt):
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    state = reference.state_dict()
    weights = unpack_weights(dict(checkpoint_tensors(folder)), fmt, 16, torch.float32)
    # The quantized checkpoint uses the canonical vocabulary; the reference is
    # the released Transformers model.
    def _reference_key(key):
        key = key.replace(".post_attn_convolution.", ".post_attention_convolution.")
        key = default_checkpoint_leaf(default_checkpoint_attn_key(key))
        if ".vision_tower." in key:
            key = key.replace(".mlp.up_proj.", ".mlp.fc1.").replace(".mlp.down_proj.", ".mlp.fc2.")
            key = key.replace(".self_attn.o_proj.", ".self_attn.out_proj.")
        return key.replace(".mlp.router.", ".mlp.gate.")

    weights = {_reference_key(key): value for key, value in weights.items()}
    for key in tuple(weights):
        if key.endswith(".message_input.kv_query") and key not in state:
            query_key = key.removesuffix(".kv_query") + ".query"
            query, mlp = weights[query_key].unflatten(0, (-1, 2)).unbind(1)
            k, v = weights.pop(key).unflatten(0, (-1, 2)).unbind(1)
            weights[query_key] = torch.stack((query, k, v, mlp), dim=1)
    for key in state:
        if key.endswith(".mlp.experts.gate_up_proj"):
            bank = key.removesuffix(".gate_up_proj")
            state[key] = torch.stack([
                torch.cat(tuple(weights.pop(f"{bank}.{i}.{part}_proj.weight") for part in ("gate", "up")))
                for i in range(state[key].size(0))
            ])
            state[bank + ".down_proj"] = torch.stack([
                weights.pop(f"{bank}.{i}.down_proj.weight") for i in range(state[key].size(0))
            ])
        elif key in weights:
            state[key] = weights.pop(key)
    assert not weights
    reference.load_state_dict(state, strict=True)
    return reference


def _tokens(model, seq, count):
    generated = []
    for _ in range(count):
        token = model(seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token.item())
        seq = torch.cat((seq, token), dim=-1)
    return generated


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("looped", [False, True])
@pytest.mark.parametrize("media", [False, True])
@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_inkling2_packed_logits_paged_and_radix(tmp_path, device, looped, fmt, media):
    source, destination = tmp_path / "source", tmp_path / "packed"
    oracle = _reference(looped, media)
    _write_source(source, oracle)
    quantize_checkpoint(source, destination, group_size=16, checkpoint_format=fmt)
    native = load_checkpoint(destination, device=device, dtype=torch.float32)
    oracle = _packed_dense_oracle(oracle, destination, fmt).to(device)
    ids = torch.tensor([[1, 7, 3, 6, 9, 5, 2, 3], [2, 8, 2, 5, 3, 1, 3, 8]], device=device)
    expected = oracle(ids, use_cache=True)
    actual = native(ids, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=2e-5)
    logical_slots = 11 if looped else 5
    assert set(actual.cache.layers) == set(range(logical_slots))
    assert set(actual.cache.convolution) == {(layer, slot) for layer in range(logical_slots) for slot in range(4)}
    assert actual.cache.get_seq_length() == ids.size(1)
    for chunk in (ids[:, :3], ids[:, 3:4], ids[:, 4:5]):
        expected = oracle(chunk, cache=expected.cache, use_cache=True)
        actual = native(chunk, cache=actual.cache, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=2e-5)
    padded = ids.clone()
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    torch.testing.assert_close(
        native(padded, attention_mask=mask).logits[mask.bool()],
        oracle(padded, attention_mask=mask).logits[mask.bool()], atol=3e-6, rtol=2e-5,
    )

    scheduler = native.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))

    def submit(key, tokens):
        scheduler.submit(key, tokens.flatten().tolist(), max_new_tokens=3)

    def drain(keys):
        output = {key: [] for key in keys}
        for _ in range(15):
            for key, token, finished in scheduler.step():
                output[key].append(token)
                assert finished == (len(output[key]) == 3)
            if all(len(tokens) == 3 for tokens in output.values()):
                return output
        raise AssertionError("Dispatcher did not finish")

    submit("left", ids[:1])
    submit("right", ids[1:])
    assert drain(("left", "right")) == {
        "left": _tokens(oracle, ids[:1], 3), "right": _tokens(oracle, ids[1:], 3),
    }
    branch = ids[:1].clone()
    branch[:, -2:] = torch.tensor([6, 8], device=device)
    submit("branch", branch)
    scheduler._admit()
    assert scheduler._active["branch"].position >= 4
    assert drain(("branch",)) == {"branch": _tokens(oracle, branch, 3)}

    if media:
        image_ids = ids.clone()
        image_ids[0, 2:4] = 47
        image_ids[1, 1] = 47
        grids = torch.tensor([[1, 1, 2], [1, 1, 1]], device=device)
        pixels = torch.linspace(-1., 1., 3 * 4 * 4 * 3, device=device).reshape(3, 4, 4, 3)
        visual = {"image_grid_thw": grids, "pixel_values": pixels}
        expected = oracle(image_ids, use_cache=True, **visual)
        actual = native(image_ids, use_cache=True, **visual)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=2e-5)
        expected_next = oracle(ids[:, :2], cache=expected.cache, use_cache=True).logits
        actual_next = native(ids[:, :2], cache=actual.cache, use_cache=True).logits
        torch.testing.assert_close(actual_next, expected_next, atol=3e-6, rtol=2e-5)
        with pytest.raises(ValueError, match="one prompt"):
            native(image_ids.flip(0), **visual)

        expected_tokens = {}
        for row, (grid, blocks) in enumerate(zip(grids, pixels.split((2, 1)), strict=True)):
            values = {"image_grid_thw": grid[None], "pixel_values": blocks}
            key, sequence = "image" + str(row), image_ids[row:row + 1]
            scheduler.submit(key, sequence.flatten().tolist(), max_new_tokens=3, processor_inputs=values)
            generated = []
            for _ in range(3):
                token = oracle(sequence, **values).logits[:, -1].argmax(-1, keepdim=True)
                generated.append(token.item())
                sequence = torch.cat((sequence, token), dim=-1)
            expected_tokens[key] = generated
        assert drain(tuple(expected_tokens)) == expected_tokens


def test_inkling2_published_mixed_expert_banks(tmp_path):
    from types import SimpleNamespace

    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.inkling2_checkpoint import normalize_inkling2_index

    weights, expected = {}, {}
    case = (
        ("w13", 64, ("gate_proj", "up_proj")),
        ("w2", 32, ("down_proj",)),
    )
    for layer in (0, 1):
        for stem, rows, projections in case:
            key = f"model.llm.layers.{layer}.mlp.experts.{stem}_weight"
            if layer == 0:
                codes = torch.arange(2 * rows * 32).reshape(2, rows, 32).remainder(16)
                codes = (codes + torch.arange(rows)[None, :, None] + torch.arange(2)[:, None, None]).remainder(16)
                pairs = codes.unflatten(-1, (-1, 2))
                weights[key] = (pairs[..., 0] | (pairs[..., 1] << 4)).byte()
                scales = torch.tensor([0.5, 1.0]).expand(2, rows, 2).contiguous()
                weights[key + "_scale"] = scales.to(torch.float8_e4m3fn)
                weights[key + "_amax"] = torch.tensor([8., 16.])
                weights[key + "_outer_scale_denominator"] = torch.tensor([16.])
                levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
                signs = torch.where(codes >= 8, -1, 1)
                decoded = levels[codes % 8] * signs * scales.repeat_interleave(16, -1)
                decoded *= torch.tensor([0.5, 1.0])[:, None, None]
            else:
                data = torch.arange(2 * rows * 32).reshape(2, rows, 32).remainder(12).float() - 6
                exponent = torch.arange(2 * rows).reshape(2, rows, 1).remainder(16).byte() + 115
                weights[key] = data.to(torch.float8_e4m3fn)
                weights[key + "_scale"] = exponent
                decoded = data * torch.exp2(exponent.float() - 127)
            for expert, bank in enumerate(decoded):
                for part, projection in enumerate(projections):
                    target = f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
                    expected[target] = bank[part::len(projections)].bfloat16().clone()

    SafeTensors.save(tmp_path / "model.safetensors", weights, metadata={"format": "pt"})
    arch = SimpleNamespace(layers_hidden=2, n_routed_experts=2, hidden_size=32, moe_intermediate_size=32)
    checked = normalize_inkling2_index(
        _checkpoint_index(tmp_path), arch, "inkling2_text", layers="model.layers", composite=False,
    )
    assert checked.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(checked.refs[name].load(rows=(1, 3)), tensor[1:3])
        assert torch.equal(checked.refs[name].load(), tensor)



@torch.inference_mode()
def test_inkling2_legacy_dense_export(tmp_path):
    oracle = _reference(looped=True, media=True)
    source, packed = tmp_path / "legacy", tmp_path / "packed"
    oracle.save_pretrained(source, save_original_format=True)
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format="gptq_v2")
    restored = load_checkpoint(packed)
    expected = _packed_dense_oracle(oracle, packed, "gptq_v2")
    tokens = torch.tensor([[1, 47, 3, 6, 9, 5]])
    inputs = {"pixel_values": torch.ones(1, 4, 4, 3), "image_grid_thw": torch.tensor([[1, 1, 1]])}
    torch.testing.assert_close(restored(tokens, **inputs).logits, expected(tokens, **inputs).logits, atol=3e-6, rtol=2e-5)
