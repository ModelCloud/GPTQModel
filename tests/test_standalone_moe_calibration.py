# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Routed and shared expert calibration, bounded replay and clean-process reload."""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies


_GROUP = 16
_SAMPLES = [[2, 3, 5, 7, 9, 11, 51], [49, 55, 59, 63, 80, 78, 37], [21, 60, 38, 53, 10, 18]]
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _projection_names(module):
    """Resolve the projection child names a decoder actually registers.

    Canonical decoders register ``gate``/``up``/``down``; older released
    layouts keep the ``*_proj`` spelling.
    """
    for names in (("gate", "up", "down"), _PROJECTIONS):
        if all(hasattr(module, name) for name in names):
            return names
    return _PROJECTIONS


_RELEASED_PROJECTIONS = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
_CANONICAL_PROJECTIONS = {released: canonical for canonical, released in _RELEASED_PROJECTIONS.items()}


def _pop_weight(checkpoint, owner, projection):
    for candidate in (projection, _CANONICAL_PROJECTIONS.get(projection, projection)):
        key = f"{owner}.{candidate}.weight"
        if key in checkpoint:
            return checkpoint.pop(key)
    raise KeyError(f"{owner}.{projection}.weight")


def _source_weight(weights, name, projection):
    for candidate in (projection, _RELEASED_PROJECTIONS.get(projection, projection)):
        key = f"{name}.{candidate}.weight"
        if key in weights:
            return weights[key]
    raise KeyError(f"{name}.{projection}.weight")
_SHAPE = {
    "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "num_local_experts": 4, "num_experts_per_tok": 2,
}


def _dense_fixture(config):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    packed = {**config, "quantization_config": {
        "quant_method": "gptq", "bits": 4, "group_size": _GROUP, "checkpoint_format": "gptq_v2",
    }}
    with torch.device("meta"):
        model = decoder_class(packed)(packed)
    shapes, projections = _source_shapes(model)
    rng = torch.Generator().manual_seed(4713)
    weights = {
        name: torch.ones(shape) if name.endswith("norm.weight") else torch.randn(shape, generator=rng) * 0.08
        for name, shape in shapes.items()
    }
    return weights, model, projections


def _fuse_expert_weights(checkpoint, prefix, count):
    owners = [f"{prefix}.{j}" for j in range(count)]
    checkpoint[prefix + ".gate_up_proj"] = torch.stack([
        torch.cat(tuple(_pop_weight(checkpoint, owner, name) for name in _PROJECTIONS[:2]))
        for owner in owners
    ])
    checkpoint[prefix + ".down_proj"] = torch.stack([
        _pop_weight(checkpoint, owner, "down_proj") for owner in owners
    ])


def _block_fp8_fixture(weights, projections):
    from tests.test_standalone_minimax_m2 import _reference_block_fp8

    encoded, expanded = dict(weights), dict(weights)
    block = 16
    for name in projections:
        encoded[name], encoded[name + "_scale_inv"], expanded[name] = _reference_block_fp8(weights[name], block, (0.002, 0.02))
    metadata = {
        "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [block, block],
    }
    return encoded, expanded, metadata


def _sarvam_checkpoint(weights, layers):
    for i in range(layers):
        prefix = f"model.layers.{i}.self_attn."
        for suffix in ("weight", "bias"):
            names = [f"{prefix}{projection}.{suffix}" for projection in ("q", "k", "v")]
            weights[f"{prefix}qkv.{suffix}"] = torch.cat([weights.pop(name) for name in names])
    return {
        name.replace("model.embed_tokens.weight", "model.word_embeddings.weight")
            .replace(".self_attn.", ".attention.").replace(".attention.o_proj.", ".attention.dense.")
            .replace(".attention.q_norm.", ".attention.query_layernorm.")
            .replace(".attention.k_norm.", ".attention.key_layernorm.")
            .replace(".mlp.gate.e_score_correction_bias", ".mlp.gate.expert_bias"): value
        for name, value in weights.items()
    }


def _write_source(root, *, fused):
    config = {**_SHAPE, "model_type": "mixtral", "sliding_window": 5}
    source, _, _ = _dense_fixture(config)
    embedding = source.get("model.embed_tokens.weight", source.get("model.token_embedding.weight"))
    embedding[:, 0] = 0.8
    embedding[48:, 0].neg_()
    embedding[:, 1] = 0.4
    for i in range(2):
        gate = source.get(
            f"model.layers.{i}.mlp.gate.weight", source[f"model.layers.{i}.mlp.router.weight"],
        ).zero_()
        gate[:, :2] = torch.tensor([[1.0, 0], [0, 0.1], [-1.0, 0], [0, -0.1]])
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    checkpoint = dict(source)
    for i in range(2):
        prefix = f"model.layers.{i}.mlp.experts"
        if fused:
            _fuse_expert_weights(checkpoint, prefix, config["num_local_experts"])
        else:
            for j in range(4):
                for name, alias in zip(("gate", "up", "down"), ("w1", "w3", "w2"), strict=True):
                    original = f"{prefix}.{j}.{name}.weight"
                    released = f"model.layers.{i}.block_sparse_moe.experts.{j}.{alias}.weight"
                    checkpoint[released] = checkpoint.pop(original)
    names = sorted(checkpoint)
    weight_map = {}
    for shard in range(2):
        filename = f"model-{shard:05d}.safetensors"
        data = {name: checkpoint[name] for name in names[shard::2]}
        save_file(data, root / filename)
        weight_map.update(dict.fromkeys(data, filename))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return source


def _column_groups(rows, group_size=_GROUP):
    energy = torch.cat([sample.flatten(0, -2) for sample in rows]).double().square().sum(dim=0)
    order = energy.argsort(descending=True, stable=True)
    result = torch.empty(order.numel(), dtype=torch.int32)
    result[order] = torch.arange(order.numel(), dtype=torch.int32) // group_size
    return result


def _capture_inputs(model, owners, samples=_SAMPLES):
    inputs = defaultdict(list)

    def capture(path):
        return lambda _module, args: inputs[path].append(args[0])

    hooks = [model.get_submodule(path).register_forward_pre_hook(capture(path)) for path in owners]
    try:
        for sample in samples:
            model(torch.tensor([sample]))
    finally:
        for hook in hooks:
            hook.remove()
    return inputs


def _check_routed_grams(model, source, fallback):
    layers = list(model.model.layers)
    names = {
        (i, j): _projection_names(expert)
        for i, layer in enumerate(layers)
        for j, expert in enumerate(layer.mlp.experts)
    }
    rows = _capture_inputs(model, [
        f"model.layers.{i}.mlp.experts.{j}.{projection}"
        for (i, j), projections in names.items()
        for projection in projections
    ])
    stale_down = 0
    for i, layer in enumerate(layers):
        for j, expert in enumerate(layer.mlp.experts):
            projections = names[(i, j)]
            prefix = f"model.layers.{i}.mlp.experts.{j}"
            gate = prefix + "." + projections[0]
            up = prefix + "." + projections[1]
            if j == 3:
                for projection in projections:
                    name = f"{prefix}.{projection}"
                    assert not rows[name], name
                    for field, val in getattr(expert, projection).state_dict().items():
                        assert torch.equal(val, fallback[f"{name}.{field}"]), (name, field)
                continue
            torch.testing.assert_close(torch.cat(rows[gate]), torch.cat(rows[up]), atol=0, rtol=0)
            for projection in projections:
                name = f"{prefix}.{projection}"
                assert torch.equal(getattr(expert, projection).g_idx, _column_groups(rows[name])), name
            dense_down = [
                F.silu(F.linear(x, source[gate + ".weight"])) * F.linear(x, source[up + ".weight"])
                for x in rows[gate]
            ]
            stale_down += not torch.equal(_column_groups(dense_down), getattr(expert, projections[2]).g_idx)
    assert stale_down, "the fixture must distinguish dense from packed gate/up replay"


def _check_shared_grams(model, weights):
    paths = [
        (
            name,
            ("input_linear", "output_linear")
            if name.endswith(".shared_experts")
            else _projection_names(model.get_submodule(name)),
        )
        for name, _ in model.named_modules()
        if name.endswith((".shared_mlp", ".shared_expert", ".shared_experts"))
    ]
    rows = _capture_inputs(model, [f"{name}.{projection}" for name, projections in paths for projection in projections])
    stale_down = 0
    for name, projections in paths:
        for projection in projections:
            key = f"{name}.{projection}"
            assert sum(values.size(-2) for values in rows[key]) == sum(map(len, _SAMPLES)), key
            assert torch.equal(model.get_submodule(key).g_idx, _column_groups(rows[key])), key
        if len(projections) == 2:
            gate, up = weights[f"{name}.input_linear.weight"].chunk(2)
        else:
            gate, up = (_source_weight(weights, name, projection) for projection in projections[:2])
        original_down = [F.silu(F.linear(x, gate.to(x))) * F.linear(x, up.to(x)) for x in rows[f"{name}.{projections[0]}"]]
        down = model.get_submodule(f"{name}.{projections[-1]}")
        stale_down += not torch.equal(_column_groups(original_down), down.g_idx)
    assert stale_down, "the fixture must distinguish dense from packed shared activation replay"


def _check_mla_grams(model):
    paths = [name for name, module in model.named_modules() if ".self_attn." in name and hasattr(module, "g_idx")]
    rows = _capture_inputs(model, paths)
    for name in paths:
        assert torch.equal(model.get_submodule(name).g_idx, _column_groups(rows[name])), name
    for i, layer in enumerate(model.model.layers):
        attn = f"model.layers.{i}.self_attn"
        query = next(
            name for name in ("q_a_proj", "q", "q_proj") if hasattr(layer.self_attn, name)
        )
        for query_rows, kv_rows in zip(rows[f"{attn}.{query}"], rows[f"{attn}.kv_a_proj_with_mqa"], strict=True):
            torch.testing.assert_close(query_rows, kv_rows, atol=0, rtol=0)


def _check_dispatch(model, device):
    prompts = {"a": [2, 51, 50, 12, 15, 43, 44], "b": [52, 49, 11, 8, 28]}
    standalone = {}
    for name, prompt in prompts.items():
        ids = torch.tensor([prompt], device=device)
        head = model(ids[:, :4], use_cache=True)
        assert head.cache.layers[0][0].size(2) == 4
        tail = model(ids[:, 4:], cache=head.cache).logits
        torch.testing.assert_close(tail, model(ids).logits[:, 4:], atol=2e-5, rtol=2e-5)
        for _ in range(3):
            token = model(ids).logits[:, -1:].argmax(dim=-1)
            ids = torch.cat((ids, token), dim=-1)
        standalone[name] = ids[0, -3:].tolist()
    continuous = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    continuous.submit("a", prompts["a"], max_new_tokens=3)
    continuous.step()
    continuous.submit("b", prompts["b"], max_new_tokens=3)
    tokens = defaultdict(list)
    finished = set()
    for _ in range(15):
        for name, token, final in continuous.step():
            tokens[name].append(token)
            if final:
                finished.add(name)
    assert finished == set(prompts)
    assert dict(tokens) == standalone


@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_mixtral_calibrates_routed_experts_in_a_clean_process(tmp_path, checkpoint_format):
    _worker(tmp_path, "mixtral", checkpoint_format)


@pytest.mark.parametrize("family, expected_projections", [
    ("olmoe", 32), ("phimoe", 32), ("qwen3_moe", 23), ("mellum", 23),
    ("granitemoe", 32), ("granitemoeshared", 36), ("granitemoe_swa", 36),
    ("qwen2_moe", 26), ("cohere2_moe", 26),
    ("glm4_moe", 26), ("sarvam_moe", 26), ("solar_open", 38), ("dots1", 26),
    ("klear", 26), ("klear_no_shared", 23),
    ("deepseek_v2", 28), ("deepseek_v2_lite", 26), ("deepseek_v3", 28), ("sarvam_mla", 26),
    ("deepseek_v3_fp8", 28), ("kimi_k2_fp8", 28),
    ("glm_moe_dsa_fp8", 32), ("glm_moe_dsa_shared_fp8", 60), ("axk2_fp8", 28),
])
def test_routed_calibration_plans_pack_all_projections(tmp_path, family, expected_projections):
    _worker(tmp_path, family, str(expected_projections))


def _worker(root, family, argument):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_moe_calibration", str(root), family, argument],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=150,
    )


@torch.inference_mode()
def _run_mixtral(root, checkpoint_format):
    from gptqmodel_torch import calibration, load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    source = root / "source"
    weights = _write_source(source, fused=checkpoint_format == "gptq_v2")
    options = {"checkpoint_format": checkpoint_format, "group_size": _GROUP}
    output = quantize_checkpoint(source, root / "calibrated", calibration_data=iter(_SAMPLES), desc_act=True, **options)
    rtn = quantize_checkpoint(source, root / "rtn", **options)
    cpu = load_checkpoint(output, device="cpu")
    _check_routed_grams(cpu, weights, dict(checkpoint_tensors(rtn)))
    _check_dispatch(cpu, "cpu")
    if torch.cuda.is_available():
        _check_dispatch(load_checkpoint(output, device="cuda"), "cuda")
    # One small Gram fits. Each larger down-projection Gram must run by itself.
    calibration._GRAM_BUDGET = 4 * 32**2
    bounded = quantize_checkpoint(source, root / "bounded", calibration_data=_SAMPLES, desc_act=True, **options)
    actual, expected = dict(checkpoint_tensors(bounded)), dict(checkpoint_tensors(output))
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[name], expected[name]) for name in actual)


@torch.inference_mode()
def _run_family(root, family, expected_projections):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    fp8 = family.endswith("_fp8")
    family = family.removesuffix("_fp8")
    shared_indexers = family == "glm_moe_dsa_shared"
    if shared_indexers:
        family = "glm_moe_dsa"
    grouped = {
        "n_routed_experts": 4, "n_shared_experts": 1, "n_group": 2, "topk_group": 1, "moe_intermediate_size": 64,
    }
    mla = {
        **grouped, "first_k_dense_replace": 1, "q_lora_rank": 48, "kv_lora_rank": 32,
        "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8, "moe_intermediate_size": 96,
    }
    extra = {
        "granitemoeshared": {"shared_intermediate_size": 48},
        "granitemoe_swa": {
            "shared_intermediate_size": 48, "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": 4, "layer_rope_theta": [0, 640.0],
        },
        "qwen2_moe": {
            "num_experts": 4, "mlp_only_layers": [0], "shared_expert_intermediate_size": 64,
            "layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4, "use_sliding_window": True,
        },
        "cohere2_moe": {
            "num_experts": 4, "num_shared_experts": 1, "first_k_dense_replace": 1, "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False, "expert_selection_fn": "sigmoid", "attention_bias": True,
            "layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4,
        },
        "glm4_moe": {**grouped, "attention_bias": True},
        "sarvam_moe": {**grouped, "use_qkv_bias": True},
        "solar_open": {
            **grouped, "max_position_embeddings": 64,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 2.0,
                                "original_max_position_embeddings": 32},
        },
        "dots1": {
            **grouped, "n_shared_experts": 2,
            "layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4,
        },
        "deepseek_v2": {**mla, "topk_method": "group_limited_greedy"},
        "deepseek_v2_lite": {
            **mla, "model_type": "deepseek_v2", "q_lora_rank": None, "n_group": 1, "moe_intermediate_size": 128,
        },
        "deepseek_v3": {**mla, "num_nextn_predict_layers": 1},
        "kimi_k2": {**mla, "hidden_size": 64, "n_group": 1},
        "glm_moe_dsa": {**mla, "index_n_heads": 4, "index_head_dim": 16, "index_topk": 3,
                       "num_nextn_predict_layers": 1},
        "axk2": {**mla, "index_n_heads": 4, "index_head_dim": 16, "index_topk": 3, "gated_norm_rank": 8},
        "sarvam_mla": {**mla, "q_lora_rank": None, "n_group": 1, "num_experts": 4, "num_shared_experts": 1},
        "qwen3_moe": {"mlp_only_layers": [0]},
        "klear": {"mlp_only_layers": [0], "moe_intermediate_size": 64},
        "klear_no_shared": {"model_type": "klear", "mlp_only_layers": [0], "n_shared_experts": 0},
        "mellum": {
            "mlp_layer_types": ["dense", "sparse"],
            "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": 4,
            "rope_parameters": {
                "full_attention": {"rope_theta": 50000.0},
                "sliding_attention": {"rope_theta": 64.0},
            },
        },
    }
    config = {**_SHAPE, "head_dim": 8, "moe_intermediate_size": 32, "model_type": family, **extra.get(family, {})}
    if shared_indexers:
        config.update(num_hidden_layers=4, first_k_dense_replace=2, index_topk_pattern="FSFS")
    weights, shell, projections = _dense_fixture(config)
    plan = calibration_plan(config["model_type"])
    assert plan.projection_keys(shell) == projections
    assert len(projections) == expected_projections
    source = root / "source"
    source.mkdir()
    checkpoint = dict(weights)
    source_config = config
    if config["model_type"] == "klear":
        source_config = dict(config, model_type="Klear", architectures=["KlearMoeForCausalLM"])
    if fp8:
        fp8_projections = projections.union(getattr(shell, "unpacked_fp8_projections", ()))
        checkpoint, weights, metadata = _block_fp8_fixture(weights, fp8_projections)
        source_config = {**config, "quantization_config": metadata}
    if family == "axk2":
        checkpoint = {
            name.replace(".self_attn.q_gate_proj.", ".self_attn.q_b_proj.")
                .replace(".mlp.fc1.", ".W_down.").replace(".mlp.fc2.", ".W_up."): tensor
            for name, tensor in checkpoint.items()
        }
    (source / "config.json").write_text(json.dumps(source_config))
    mtp = f"model.layers.{config['num_hidden_layers']}.eh_proj.weight"
    if family in {"glm4_moe", "deepseek_v3", "glm_moe_dsa"}:
        checkpoint[mtp] = torch.ones(32, 64)
    rotary = "model.layers.0.self_attn.rotary_emb.inv_freq"
    if family == "kimi_k2":
        checkpoint[rotary] = torch.ones(8, dtype=torch.bfloat16)
    if family == "sarvam_moe":
        checkpoint = _sarvam_checkpoint(checkpoint, config["num_hidden_layers"])
    if family.startswith("granite"):
        for i in range(config["num_hidden_layers"]):
            block = f"model.layers.{i}.mlp"
            released_block = f"model.layers.{i}.block_sparse_moe"
            _fuse_expert_weights(checkpoint, block + ".experts", config["num_local_experts"])
            for canonical, original in (
                ("experts.gate_up_proj", "input_linear.weight"), ("experts.down_proj", "output_linear.weight"),
                ("router.weight", "router.layer.weight"),
            ):
                checkpoint[f"{released_block}.{original}"] = checkpoint.pop(f"{block}.{canonical}")
    save_file(checkpoint, source / "model.safetensors")
    target = quantize_checkpoint(source, root / "packed", group_size=_GROUP, checkpoint_format="gptq_v2",
                                 calibration_data=_SAMPLES, desc_act=True)
    packed = dict(checkpoint_tensors(target))
    export_key = getattr(shell, "checkpoint_export_key", None) or (lambda name: name)
    assert {export_key(name) for name in projections} == {
        name.removesuffix(".qweight") + ".weight" for name in packed if name.endswith(".qweight")
    }
    if config["model_type"] == "klear":
        for name, tensor in checkpoint.items():
            if name.endswith((".coefficient.weight", ".coefficient.bias", ".expert_bias", ".mlp.router.weight")):
                torch.testing.assert_close(packed[name], tensor, atol=0, rtol=0)
    elif family == "axk2":
        assert all(torch.equal(packed[name], weights[name]) for name in shell.unpacked_fp8_projections)
    if mtp in checkpoint:
        assert mtp not in packed
    if fp8:
        expanded = root / "expanded"
        expanded.mkdir()
        (expanded / "config.json").write_text(json.dumps(config))
        save_file(weights, expanded / "model.safetensors")
        reference = quantize_checkpoint(expanded, root / "reference", group_size=_GROUP, checkpoint_format="gptq_v2",
                                        calibration_data=_SAMPLES, desc_act=True)
        reference_tensors = dict(checkpoint_tensors(reference))
        assert packed.keys() == reference_tensors.keys()
        assert all(torch.equal(tensor, reference_tensors[name]) for name, tensor in packed.items())
    if family == "kimi_k2":
        checkpoint[rotary] = torch.ones(9, dtype=torch.bfloat16)
        save_file(checkpoint, source / "model.safetensors")
        with pytest.raises(ValueError, match="Invalid Kimi K2 rotary frequency buffer"):
            quantize_checkpoint(source, root / "invalid", group_size=_GROUP, checkpoint_format="gptq_v2")
    attn = shell.model.layers[0].self_attn
    query = "q_a_proj" if hasattr(attn, "q_a_proj") else ("q" if hasattr(attn, "q") else "q_proj")
    q_groups = packed[f"model.layers.0.self_attn.{query}.g_idx"]
    assert not torch.equal(q_groups, torch.arange(q_groups.numel(), dtype=torch.int32) // _GROUP)
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        model = load_checkpoint(target, device=device)
        _check_dispatch(model, device)
        if device == "cpu" and any(".shared_" in name for name in projections):
            _check_shared_grams(model, weights)
        if device == "cpu" and hasattr(attn, "kv_a_proj_with_mqa"):
            _check_mla_grams(model)
        if shared_indexers:
            ids = torch.tensor([_SAMPLES[0]], device=device)
            cache = model(ids, use_cache=True).cache
            assert [rotary.size(-1) for _, rotary in cache.layers.values()] == [24, 8, 24, 8]
        if family == "mellum":
            assert model.layer_windows == (None, 4)
            ids = torch.tensor([[2, 7, 13, 20, 22, 25]], device=device)
            rotations = model.rotary_embeddings(torch.arange(ids.size(1), device=device)[None], model.dtype)
            assert not torch.equal(rotations[None][0], rotations[4][0])
            for layer, window in zip(model.model.layers, model.layer_windows, strict=True):
                assert model.rotary_for_layer(layer, rotations) is rotations[window]
            cache = model(ids, use_cache=True).cache
            assert [layer[0].size(2) for layer in cache.layers.values()] == [6, 3]


if __name__ == "__main__":
    _block_model_dependencies()
    torch.set_num_threads(1)
    root, family, argument = sys.argv[1:]
    if family == "mixtral":
        _run_mixtral(Path(root), argument)
    else:
        _run_family(Path(root), family, int(argument))
