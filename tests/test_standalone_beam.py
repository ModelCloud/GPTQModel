# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone causal Beam packing and mixed-window generation."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def fp8_metadata():
    weights = {"strategy": "channel", "type": "float", "num_bits": 8, "dynamic": False, "symmetric": True}
    return {
        "quant_method": "compressed-tensors", "format": "float-quantized", "quantization_status": "compressed",
        "config_groups": {"FP8_DYNAMIC": {"format": "float-quantized", "targets": ["Linear"], "weights": weights}},
    }


def unpack_weights(tensors, kind, group_size, dtype):
    dense = {key: value for key, value in tensors.items() if not key.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))}
    awq_order = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    gptq_order = torch.arange(0, 32, 4, dtype=torch.int32)
    for key, packed in tensors.items():
        if not key.endswith(".qweight"):
            continue
        owner = key.removesuffix(".qweight")
        scales, zeros = tensors[owner + ".scales"].float(), tensors[owner + ".qzeros"]
        if kind == "gemm":
            codes = ((packed.unsqueeze(-1) >> awq_order) & 15).flatten(-2)
            zeros = ((zeros.unsqueeze(-1) >> awq_order) & 15).flatten(-2)
            groups = torch.arange(codes.size(0)) // group_size
        else:
            codes = ((packed[:, None] >> gptq_order[None, :, None]) & 15).flatten(0, 1)
            zeros = ((zeros.unsqueeze(-1) >> gptq_order) & 15).flatten(-2)
            groups = tensors[owner + ".g_idx"].long()
            if kind == "gptq":
                zeros = (zeros + 1) % 16
        dense[owner + ".weight"] = ((codes - zeros[groups]) * scales[groups]).T.to(dtype).contiguous()
    return dense


@pytest.fixture(scope="module", params=["bf16", "fp8"])
def beam_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import BeamForCausalLM

    from tests.test_beam_token_classification_local_port import released_layout, tiny_config

    source = tmp_path_factory.mktemp("beam-source")
    mode = request.param
    config = tiny_config(hidden_size=32, intermediate_size=64, head_dim=8, moe_intermediate_size=32,
                         final_logit_softcapping=0.4, attn_implementation="eager")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(689)
        reference = BeamForCausalLM(config).to(torch.bfloat16).eval()
        sparse = reference.model.layers[1].mlp.gate.float()
        sparse.e_score_correction_bias.copy_(torch.tensor([-0.81, -0.86, -1.13, -1.03]))
        for key, parameter in reference.named_parameters():
            if key.endswith(".gate_bias") or "norm.weight" in key:
                parameter.uniform_(0.45, 1.25)
            else:
                parameter.normal_(std=0.08)
    physical = released_layout(reference)
    projections = {
        key for key, value in physical.items()
        if value.ndim == 2 and "model.layers." in key and not key.endswith(".mlp.gate.weight")
    }
    reference_config = config.to_dict() | {"architectures": ["BeamForCausalLM"]}
    payload = reference_config | {"auto_map": {"AutoModelForCausalLM": "missing.Model"}}
    if mode == "fp8":
        for key in projections:
            values = physical[key].float()
            scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448
            physical[key + "_scale"] = scale.bfloat16()
            physical[key] = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        payload["quantization_config"] = fp8_metadata()
    (source / "config.json").write_text(json.dumps(payload))
    save_file(physical, source / "model.safetensors")
    kind = "gemm" if mode == "bf16" else "gptq_v2"
    packed = source / "packed"
    _worker(f"sharded_{'convert' if mode == 'bf16' else 'convert_gptq_v2'}", source, "cpu", packed)
    assert (packed / "model.safetensors.index.json").is_file()
    oracle_dir = source / "oracle"
    oracle_dir.mkdir()
    (oracle_dir / "config.json").write_text(json.dumps(reference_config))
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    packed_weights = dict(checkpoint_tensors(packed))
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_moe_router

    shell_keys = set(_source_shapes(load_checkpoint(packed, device="cpu"))[0])

    def canonical(name):
        attn = canonicalize_attn_key(name)
        for candidate in (
            canonicalize_moe_router(canonicalize_checkpoint_leaf(attn)),
            canonicalize_checkpoint_leaf(attn),
            attn,
            name,
        ):
            if candidate in shell_keys:
                return candidate
        return name

    canonical_physical = {canonical(key): value for key, value in physical.items()}
    canonical_projections = {canonical(key) for key in projections}
    released_of = {canonical(key): key for key in physical}
    if mode == "fp8":
        from gptqmodel_torch.checkpoint import _checkpoint_index
        from gptqmodel_torch.fp8_checkpoint import dequantize_channel_fp8_index
        from gptqmodel_torch.gptq import quantize_gptq_weight

        index = dequantize_channel_fp8_index(_checkpoint_index(source), projections)
        for key in projections:
            weight = (physical[key].float() * physical[key + "_scale"].float()).bfloat16()
            torch.testing.assert_close(index.refs[key].load(rows=(1, 3)), weight[1:3], rtol=0, atol=0)
            expected = quantize_gptq_weight(weight, group_size=32, checkpoint_format=kind)
            owner = canonical(key).removesuffix(".weight")
            for suffix, tensor in expected.items():
                assert torch.equal(packed_weights[f"{owner}.{suffix}"], tensor)
    assert len({name for name in packed_weights if name.endswith(".qweight")}) == len(projections) == 25
    assert all(torch.equal(packed_weights[key], value) for key, value in canonical_physical.items()
               if key not in canonical_projections and not key.endswith("_scale"))
    oracle_weights = {
        released_of.get(name, name): value
        for name, value in unpack_weights(packed_weights, kind, 32, torch.bfloat16).items()
    }
    # The stock oracle stacks each expert's gate/up rows into a fused bank.
    import pcre as _pcre

    expert_keys = {}
    for name in list(oracle_weights):
        match = _pcre.match(
            r"(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", name,
        )
        if match is not None:
            base, index, projection = match.groups()
            expert_keys.setdefault(base, {}).setdefault(int(index), {})[projection] = oracle_weights.pop(name)
    for base, experts in expert_keys.items():
        indices = sorted(experts)
        oracle_weights[base + ".gate_up_proj"] = torch.stack([
            torch.cat((experts[index]["gate_proj"], experts[index]["up_proj"])) for index in indices
        ])
        oracle_weights[base + ".down_proj"] = torch.stack([experts[index]["down_proj"] for index in indices])
    save_file(oracle_weights, oracle_dir / "model.safetensors")
    return packed, oracle_dir


def generation(model, prompt, count, device):
    tokens = torch.tensor([prompt], device=device)
    cache, picks = None, []
    for _ in range(count):
        output = model(tokens, cache=cache, use_cache=True, logits_to_keep=1)
        cache = output.cache
        tokens = output.logits[:, -1:].argmax(-1)
        picks.append(tokens.item())
    return picks


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable",
))])
@torch.inference_mode()
def test_beam_packed_mixed_windows_and_radix(beam_checkpoint, device):
    from transformers import BeamForCausalLM

    from gptqmodel_torch import load_checkpoint

    packed, oracle = beam_checkpoint
    model = load_checkpoint(packed, device=device)
    reference = BeamForCausalLM.from_pretrained(oracle, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    assert model.layer_windows == (3, None)
    route = model.model.layers[1].mlp.router
    assert route.weight.dtype == route.e_score_correction_bias.dtype == torch.float32
    ids = torch.tensor([[3, 5, 7, 11, 13, 17], [2, 19, 7, 11, 23, 29]], device=device)
    positions = torch.arange(ids.size(1), device=device) + 4096
    actual = model(ids[:, :4], position_ids=positions[None, :4], use_cache=True)
    expected = reference(ids[:, :4], position_ids=positions[None, :4], use_cache=True)
    assert actual.cache.layers[0][0].size(2) == 2
    assert actual.cache.layers[1][0].size(2) == 4
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-3, rtol=2e-3)
    actual = model(ids[:, 4:], position_ids=positions[None, 4:], cache=actual.cache, logits_to_keep=1)
    expected = reference(ids[:, 4:], position_ids=positions[None, 4:], cache=expected.cache, logits_to_keep=1)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-3, rtol=2e-3)

    prompts = {"first": [3, 5, 7, 11, 13, 17], "second": [3, 5, 7, 11, 13, 19], "short": [2, 5, 7]}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("first", prompts["first"], max_new_tokens=3)
    events = [event for _ in range(4) for event in engine.step()]
    assert engine._prefix
    for name in ("second", "short"):
        engine.submit(name, prompts[name], max_new_tokens=3)
    events.extend(event for _ in range(12) for event in engine.step())
    observed = defaultdict(list)
    for name, token, _ in events:
        observed[name].append(token)
    assert dict(observed) == {name: generation(reference, tokens, 3, device) for name, tokens in prompts.items()}


def test_beam_group_selection_and_causal_checkpoint_guards():
    from gptqmodel_torch.beam import StandaloneBeam, beam_route
    from gptqmodel_torch.fp8_checkpoint import validate_channel_fp8_config

    logits = torch.zeros(1, 4)
    correction = torch.tensor([-1., -1., -2., -2.])
    weights, indices = beam_route(logits, correction, 2, 1, 2, True, stable=True)
    assert indices.tolist() == [[0, 1]]
    torch.testing.assert_close(weights, torch.tensor([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="BeamForCausalLM"):
        StandaloneBeam({"model_type": "beam", "architectures": ["BeamForTokenClassification"]})
    bad = fp8_metadata()
    bad["config_groups"]["FP8_DYNAMIC"]["weights"]["strategy"] = "tensor"
    with pytest.raises(ValueError, match="per-channel"):
        validate_channel_fp8_config(bad)


def test_beam_release_tensor_inventory():
    from gptqmodel_torch.beam import StandaloneBeam
    from gptqmodel_torch.checkpoint import _source_shapes

    with torch.device("meta"):
        model = StandaloneBeam({"model_type": "beam", "quantization_config": {
            "bits": 4, "quant_method": "awq", "group_size": 128, "format": "gemm",
        }})
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 38_366 and len(projections) == 37_901
    inventory = {key: (shape, "F32" if key in model.keep_in_fp32 or key.endswith(".e_score_correction_bias") else "BF16")
                 for key, shape in shapes.items()}
    data = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(data).hexdigest() == "3469cc42aec23d5a706d23b1b38f0b2c08afe71b9f85c5f7815fca28d3988f50"
    for key in projections:
        shape, _ = inventory[key]
        inventory[key] = (shape, "F8_E4M3")
        inventory[key + "_scale"] = ((shape[0], 1), "BF16")
    data = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    assert len(inventory) == 76_267
    assert hashlib.sha256(data).hexdigest() == "064c4dedb175b12a1ccc71fb81d11756ceac18b0cedc99f19df6b08d9250cea4"


@torch.inference_mode()
def test_beam_gated_mlp_preserves_optional_activation_limit():
    from torch.nn import functional as F

    from gptqmodel_torch.beam import _BeamMLP

    layer = _BeamMLP({"hidden_size": 4, "intermediate_size": 6}, None, post_activation_limit=0.3)
    layer.to(torch.bfloat16)
    layer.gate.weight.fill_(0.5)
    layer.up.weight.fill_(0.75)
    layer.down.weight.fill_(0.5)
    x = torch.tensor([[1, 2, 3, 4], [-1, -2, -3, -4]], dtype=torch.bfloat16)
    gate = F.silu(F.linear(x, layer.gate.weight).float())
    up = F.linear(x, layer.up.weight).float()
    assert gate.max() > 0.3 and up.min() < -0.3 and up.max() > 0.3
    hidden = (gate.clamp(max=0.3) * up.clamp(-0.3, 0.3)).to(x.dtype)
    torch.testing.assert_close(layer(x), F.linear(hidden, layer.down.weight), rtol=0, atol=0)


@torch.inference_mode()
def test_beam_gated_mlp_activation_limit_changes_the_output():
    from gptqmodel_torch.beam import _BeamMLP

    layer = _BeamMLP({"hidden_size": 4, "intermediate_size": 6}, None, post_activation_limit=0.3)
    layer.to(torch.bfloat16)
    layer.gate.weight.fill_(0.5)
    layer.up.weight.fill_(0.75)
    layer.down.weight.fill_(0.5)
    x = torch.tensor([[1, 2, 3, 4], [-1, -2, -3, -4]], dtype=torch.bfloat16)

    limited = layer(x)
    layer.post_activation_limit = None
    unlimited = layer(x)

    assert not torch.equal(limited, unlimited)
