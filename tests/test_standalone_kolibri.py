# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify Kolibri's packed layouts, shared sparse KV, and continuous decoding."""

import hashlib
import json
from unittest.mock import patch

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_minimax_m3 import _unpack
from tests.test_standalone_moe_calibration import _capture_inputs, _column_groups


_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]
_PROMPTS = {
    "producer": [3, 5, 7, 9, 10, 8, 4, 8, 6],
    "consumer": [3, 5, 7, 9, 10, 8, 4, 3, 7, 8, 4, 11],
}
_CALIBRATION_IDS = tuple(_PROMPTS.values())


def _config(indexed):
    config = {
        "model_type": "kolibri1_1" if indexed else "kolibri1",
        "vocab_size": 48,
        "hidden_size": 32,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 4,
        "sliding_window": 4,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 32,
        "moe_intermediate_size": 32,
        "pad_token_id": 0,
    }
    if indexed:
        config.update(
            architectures=["Kolibri1_1ForCausalLM"],
            num_hidden_layers=5,
            layer_types=["sliding_attention", "indexed_attention", "sliding_attention", "indexed_attention", "indexed_attention"],
            kv_source_layers=[0, 1, 2, 1, 1],
            index_layers=[1, 3],
            mlp_only_layers=[0],
            mlp_only_intermediate_size=32,
            index_topk=2,
            index_pool_size=4,
            index_compression=2,
            index_num_heads=1,
            index_num_sink_tokens=1,
            index_num_local_tokens=1,
        )
    else:
        config.update(architectures=["Kolibri1ForCausalLM"], use_sliding_window=True,
                      layer_types=["sliding_attention", "full_attention"] * 2)
    return config


def _upstream(config):
    from transformers import Kolibri1_1Config, Kolibri1_1ForCausalLM, Kolibri1Config, Kolibri1ForCausalLM

    config_class, decoder = ((Kolibri1_1Config, Kolibri1_1ForCausalLM)
                             if config["model_type"] == "kolibri1_1" else (Kolibri1Config, Kolibri1ForCausalLM))
    return decoder._from_config(config_class.from_dict(config), attn_implementation="sdpa").eval()


@pytest.fixture(scope="module", params=[False, True], ids=["kolibri-1", "kolibri-1.1"])
def source(request, tmp_path_factory):
    config = _config(request.param)
    torch.manual_seed(298)
    model = _upstream(config)
    with torch.no_grad():
        for layer in model.model.layers:
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.e_score_correction_bias.copy_(torch.tensor([-0.16, 0.21, 0.05]))
    root = tmp_path_factory.mktemp(config["model_type"])
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    SafeTensors.save(root / "model.safetensors", dict(model.state_dict()))
    return root, config


@pytest.fixture(scope="module")
def activated(source):
    from gptqmodel_torch import calibration
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    root, config = source
    observed = {}
    fit, phases = calibration._inverse_factor, calibration._phase_fits

    def record_phase(layer, phase, *args):
        path = phase.groups[0][0]
        if path not in {"self_attn.q", "self_attn.out", "mlp.shared_experts.down"}:
            yield from phases(layer, phase, *args)
            return
        name = f"model.layers.{layer.self_attn.index}.{path}"

        def record_gram(hessian, *options):
            assert name not in observed
            observed[name] = hessian.clone()
            return fit(hessian, *options)

        with patch.object(calibration, "_inverse_factor", record_gram):
            yield from phases(layer, phase, *args)

    with patch.object(calibration, "_phase_fits", record_phase):
        path = quantize_checkpoint(
            root, root / "activated", group_size=16, checkpoint_format="gptq_v2",
            calibration_data=_CALIBRATION_IDS, desc_act=True,
        )
    return path, config, observed


@pytest.fixture(scope="module", params=["gemm", "gptq_v2", "activated"], ids=["awq", "gptq-v2", "activated"])
def packed(source, request):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    if request.param == "activated":
        path, config, _ = request.getfixturevalue("activated")
        return path, config
    root, config = source
    path = quantize_checkpoint(root, root / request.param, group_size=32, checkpoint_format=request.param)
    return path, config


def _oracle(path, config, device):
    from tests.test_standalone_llama import released_state_dict

    model = _upstream(config).to(device)
    weights = _unpack(path, device)
    state = released_state_dict(model, weights)

    def pick(*keys):
        for key in keys:
            if key in weights:
                return weights[key]
        raise KeyError(keys[0])

    for name in model.state_dict():
        prefix, _, field = name.rpartition(".")
        if name.endswith(".experts.gate_up_proj"):
            state[name] = torch.stack([
                torch.cat((
                    pick(f"{prefix}.{i}.gate.weight", f"{prefix}.{i}.gate_proj.weight"),
                    pick(f"{prefix}.{i}.up.weight", f"{prefix}.{i}.up_proj.weight"),
                ))
                for i in range(config["num_experts"])
            ])
        elif name.endswith(".experts.down_proj"):
            state[name] = torch.stack([
                pick(f"{prefix}.{i}.down.weight", f"{prefix}.{i}.down_proj.weight")
                for i in range(config["num_experts"])
            ])
    model.load_state_dict(state, strict=True)
    return model


def _greedy(model, prompt, device):
    ids = torch.tensor([prompt], device=device)
    result = model(ids, use_cache=True)
    tokens = []
    for _ in range(3):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        result = model(token, cache=result.cache, use_cache=True)
    return tokens


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_packed_kolibri_cache_and_requests(packed, device):
    from gptqmodel_torch import load_checkpoint

    path, config = packed
    oracle = _oracle(path, config, device)
    model = load_checkpoint(path, device=device)
    ids = torch.tensor([[0, 0, 3, 7, 4, 6, 8, 9, 11, 14, 20], [1, 2, 5, 7, 4, 6, 8, 9, 11, 14, 20]], device=device)
    valid = ids.ne(0)
    prefix = 9
    expected = oracle(ids, attention_mask=valid, use_cache=False).logits
    actual = model(ids, attention_mask=valid).logits
    torch.testing.assert_close(actual[valid], expected[valid], rtol=4e-4, atol=3e-5)
    cached = model(ids[:, :prefix], attention_mask=valid[:, :prefix], use_cache=True).cache
    output = model(ids[:, prefix:], attention_mask=valid, cache=cached, use_cache=True)
    torch.testing.assert_close(output.logits, expected[:, prefix:], rtol=4e-4, atol=3e-5)
    assert cached.get_seq_length() == ids.size(1)
    if config["model_type"] == "kolibri1_1":
        assert set(cached.layers) == {0, 1, 2}
        assert cached.layers[1][0].size(-2) == ids.size(1)
    assert cached.layers[0][0].size(-2) == config["sliding_window"] - 1

    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    expected_tokens = {name: _greedy(oracle, seq, device) for name, seq in _PROMPTS.items()}
    assert expected_tokens == {name: _greedy(model, seq, device) for name, seq in _PROMPTS.items()}
    observed = {name: [] for name in _PROMPTS}
    reused = set()
    forward = dispatcher.forward

    def record(**kwargs):
        reused.update((req.prompt_length, req.position) for req in kwargs["cache"].requests)
        return forward(**kwargs)

    dispatcher.forward = record
    dispatcher.submit("producer", _PROMPTS["producer"], max_new_tokens=3)
    for _ in range(4):
        assert dispatcher.step() == []
    dispatcher.submit("consumer", _PROMPTS["consumer"], max_new_tokens=3)
    for _ in range(32):
        for name, token, _ in dispatcher.step():
            observed[name].append(token)
        if all(len(tokens) == 3 for tokens in observed.values()):
            break
    assert observed == expected_tokens
    assert min(position for length, position in reused if length == len(_PROMPTS["consumer"])) == 4


@torch.inference_mode()
def test_kolibri_calibration_observes_downstream_packed_inputs(activated):
    from gptqmodel_torch import load_checkpoint

    path, config, observed = activated
    model = load_checkpoint(path)
    owners = [
        f"model.layers.{i}.self_attn.{projection}"
        for i in range(config["num_hidden_layers"])
        for projection in ("q", "out")
    ]
    owners.extend(f"model.layers.{i}.mlp.shared_experts.down" for i in range(1, config["num_hidden_layers"]))
    assert set(owners).issubset(observed)
    inputs = _capture_inputs(model, owners, _CALIBRATION_IDS)
    for name in owners:
        rows = inputs[name]
        assert torch.equal(model.get_submodule(name).g_idx, _column_groups(rows, group_size=16)), name
        matrix = torch.cat(rows, dim=1).flatten(0, 1).double()
        expected = matrix.T @ matrix / len(matrix)
        error = (observed[name].double() - expected).norm() / expected.norm()
        assert error <= 1e-6, (name, error)

    if model.indexed:
        _check_indexed_replay_state(model)


def _check_indexed_replay_state(model):
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.llama import _window_mask

    plan = calibration_plan("kolibri1_1")
    for tokens in _CALIBRATION_IDS:
        hidden = model.embed(torch.tensor([tokens]))
        inputs = plan.initial_layer_inputs(model, hidden)
        state = inputs["state"]
        assert state.timeline.positions.numel() == len(tokens)
        rotations = model.rotary_embeddings(torch.arange(len(tokens))[None], hidden.dtype)
        for index, (layer, window) in enumerate(zip(model.model.layers, model.layer_windows, strict=True)):
            mask = None if window is None else _window_mask(None, None, 0, len(tokens), window, hidden, index)
            pool, shared = state.pool, state.shared.copy()
            replayed = plan.replay(model, layer, hidden, rotations, mask, **inputs)
            assert state.pool is pool
            assert state.shared.keys() == shared.keys()
            assert all(state.shared[source] is kv for source, kv in shared.items())
            hidden = plan.advance(model, layer, hidden, rotations, mask, **inputs)
            torch.testing.assert_close(hidden, replayed, atol=0, rtol=0)
            if index in model.config["index_layers"]:
                assert state.pool is not pool and state.pool.shape[1] == len(tokens)
            else:
                assert state.pool is pool
            if 1 <= index < 4:
                assert state.shared[1][0].size(-2) == len(tokens)
            else:
                assert not state.shared


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_kolibri_index_ties_and_nvfp4_midpoints(device):
    from transformers.models.kolibri1_1.modeling_kolibri1_1 import nvfp4_fake_quantize

    from gptqmodel_torch.kolibri_attention import IndexedTimeline, KolibriIndex, round_nvfp4

    operands = torch.tensor(
        [[-6, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]],
        device=device, dtype=torch.bfloat16,
    )
    torch.testing.assert_close(round_nvfp4(operands), nvfp4_fake_quantize(operands), rtol=0, atol=0)

    # Every index score ties. The first completed group wins, and the sink and
    # final token remain visible even when they fall outside the pool.
    config = _config(True)
    indexer = KolibriIndex(config, 1)
    hidden = torch.zeros(1, 9, 32, device=device)
    timeline = IndexedTimeline(hidden, None, None)
    query = torch.zeros(1, 4, 9, 16, device=device)
    key = torch.zeros(1, 2, 9, 16, device=device)
    value = torch.arange(9, device=device).float().view(1, 1, 9, 1).expand_as(key).contiguous()
    output, pool = indexer(query, key, value, timeline, None)
    assert pool[0, -1].tolist() == [0, 1]
    selected = torch.tensor([0, 1, 2, 8], device=device)
    expected = round_nvfp4(value)[0, 0, selected].mean(0)
    torch.testing.assert_close(output[0, 0, -1], expected, rtol=0, atol=0)


@pytest.mark.parametrize("indexed,counts,digest", [
    (False, (58_353, 57_950), "cd618e6d8e3a86e9089af82085c34d26edd2c263098bcaff0874751f554e22ac"),
    (True, (56_027, 55_634), "b3bdd9108b95ea8fa118a6106384a48f44d84b95332385e32e8f8a7b5ac65d38"),
])
def test_kolibri_published_shapes(indexed, counts, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "kolibri1_1" if indexed else "kolibri1",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert (len(shapes), len(projections)) == counts
    computed = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert computed == digest
