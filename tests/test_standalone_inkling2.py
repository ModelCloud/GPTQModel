# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_inkling2_local_port import tiny_config
from tests.test_standalone_beam import unpack_weights


def _reference(looped):
    from transformers import AutoConfig, AutoModelForCausalLM

    settings = tiny_config()["text_config"]
    settings.update(
        num_hidden_layers=5, n_layers_per_attn_res_block=1, sliding_window_size=3, log_scaling_n_floor=3,
        moe_intermediate_size=32, eos_token_id=0, layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid"],
    )
    if looped:
        settings.update(loop_layer_index_start=1, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8)
    config = AutoConfig.for_model("inkling2_loop_text" if looped else "inkling2_text", **settings,
                                  attn_implementation="eager")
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
    state = reference.state_dict()
    weights = unpack_weights(dict(checkpoint_tensors(folder)), fmt, 16, torch.float32)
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
@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_inkling2_packed_logits_paged_and_radix(tmp_path, device, looped, fmt):
    source, destination = tmp_path / "source", tmp_path / "packed"
    oracle = _reference(looped)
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

    scheduler = native.continuous_dispatch(page_size=2, max_batch_size=2)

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
        pytest.fail("Dispatcher did not finish")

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
