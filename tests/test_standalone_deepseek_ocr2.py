# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-OCR2 safetensors ownership, hybrid vision and paged text parity."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import _worker


def _fuse_expert_banks(tensors, layers, count):
    for layer in layers:
        owner = f"model.language_model.layers.{layer}.mlp.experts"
        gate_up, down = [], []
        for expert in range(count):
            parts = {}
            for part in ("gate", "up", "down"):
                for candidate in (part, f"{part}_proj"):
                    key = f"{owner}.{expert}.{candidate}.weight"
                    if key in tensors:
                        parts[part] = tensors.pop(key)
                        break
            gate, up, down_weight = parts["gate"], parts["up"], parts["down"]
            gate_up.append(torch.cat((gate, up)))
            down.append(down_weight)
        tensors[f"{owner}.gate_up_proj"] = torch.stack(gate_up)
        tensors[f"{owner}.down_proj"] = torch.stack(down)
    return tensors


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def ocr_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import DeepseekOcr2Config, DeepseekOcr2ForConditionalGeneration

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    config = DeepseekOcr2Config(
        image_token_id=63,
        text_config={
            "hidden_size": 32, "vocab_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "moe_intermediate_size": 32,
            "n_routed_experts": 4, "n_shared_experts": 2, "num_experts_per_tok": 2,
            "mlp_layer_types": ["dense", "sparse"],
        },
        vision_config={
            "sam_config": {
                "hidden_size": 16, "output_channels": 8, "downsample_channels": [16, 32], "image_size": 128,
                "patch_size": 2, "num_hidden_layers": 2, "num_attention_heads": 2, "window_size": 14,
                "global_attn_indexes": [1], "mlp_dim": 32,
            },
            "encoder_config": {
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2,
            },
        },
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(533)
        reference = DeepseekOcr2ForConditionalGeneration(config).eval()
        for name, weight in reference.named_parameters():
            if "norm" not in name:
                weight.normal_(std=0.12)
    source = tmp_path_factory.mktemp("deepseek-ocr2")
    (source / "config.json").write_text(json.dumps(config.to_dict() | {
        "architectures": ["DeepseekOcr2ForConditionalGeneration"], "auto_map": {"AutoModel": "missing.Model"},
    }))
    save_file(reference.state_dict(), source / "model.safetensors")
    kind = request.param
    packed = source / "packed"
    _worker("convert" if kind == "gemm" else "convert_gptq_v2", source, "cpu", packed)
    tensors = dict(checkpoint_tensors(packed))
    projection_names = {name for name in tensors if name.endswith(".qweight")}
    assert len(projection_names) == 26
    assert all(name.startswith("model.language_model.layers.") for name in projection_names)
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_moe_router
    from gptqmodel_torch.deepseek_ocr2 import _checkpoint_key

    def canonical(name):
        mapped = canonicalize_attn_key(_checkpoint_key(name))
        # The SAM grid block keeps its released ``lin1``/``lin2`` MLP names, so
        # it skips the generic FFN leaf table.
        if ".sam_encoder." not in mapped:
            mapped = canonicalize_checkpoint_leaf(canonicalize_moe_router(mapped))
        return mapped

    assert all(
        torch.equal(weight, tensors[canonical(name)])
        for name, weight in reference.state_dict().items()
        if name.startswith("model.vision_tower.") or name.endswith(".mlp.router.weight")
    )
    dense_weights = _fuse_expert_banks(unpack_weights(tensors, kind, 32, torch.float32), (1,), 4)
    port_names = {canonical(name): name for name in reference.state_dict()}
    from gptqmodel_torch.checkpoint_keys import moe_router_checkpoint_candidates

    def to_port(name):
        if name in port_names:
            return port_names[name]
        for candidate in moe_router_checkpoint_candidates(name):
            if candidate in reference.state_dict():
                return candidate
        return name

    reference.load_state_dict(
        {to_port(name): weight for name, weight in dense_weights.items()}, strict=True,
    )
    return packed, reference


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_image_groups_and_paged_generation(ocr_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, reference = ocr_checkpoint
    model = load_checkpoint(packed, device=device)
    oracle = reference.to(device)
    assert model.get_input_embeddings().weight is not model.lm_head.weight
    assert model.model.language_model.layers[1].mlp.router.weight.dtype == torch.float32
    rng = torch.Generator().manual_seed(194)
    global_pixels = torch.randn(2, 3, 128, 128, generator=rng, device="cpu").to(device)
    local_pixels = torch.randn(1, 3, 96, 96, generator=rng, device="cpu").to(device)
    media = [
        {"pixel_values": global_pixels[:1], "pixel_values_local": local_pixels, "num_local_patches": [1]},
        {"pixel_values": global_pixels[1:]},
    ]
    ids = [torch.tensor([[2, *([63] * count), 5, 7, 11]], device=device) for count in (401, 257)]
    calls = 0

    def count_calls(*_):
        nonlocal calls
        calls += 1

    hook = model.model.vision_tower.register_forward_pre_hook(count_calls)
    with pytest.raises(ValueError, match="local views require global"):
        model(ids[0], pixel_values_local=local_pixels)
    with pytest.raises(ValueError, match="num_local_patches"):
        model(ids[0], **(media[0] | {"num_local_patches": [0]}))
    with pytest.raises(ValueError, match="placeholder group"):
        model(ids[0][:, 2:], **media[0])
    crossing = torch.tensor([[63] * 400, [63] * 258 + [0] * 142], device=device)
    with pytest.raises(ValueError, match="placeholder group"):
        model(crossing, pixel_values=global_pixels, pixel_values_local=local_pixels, num_local_patches=[1, 0])
    assert calls == 0
    hook.remove()
    expected = defaultdict(list)
    for row, (prompt, kwargs) in enumerate(zip(ids, media, strict=True)):
        features = model.get_image_features(**kwargs)
        reference_features = oracle.get_image_features(**kwargs).pooler_output
        assert len(features) == 1
        torch.testing.assert_close(features[0], reference_features[0], atol=8e-5, rtol=8e-5)
        reference_logits = oracle(prompt, **kwargs, use_cache=False).logits
        before = model(prompt[:, :-2], **kwargs, use_cache=True)
        after = model(prompt[:, -2:], cache=before.cache, use_cache=True)
        torch.testing.assert_close(before.logits, reference_logits[:, :-2], atol=8e-5, rtol=8e-5)
        torch.testing.assert_close(after.logits, reference_logits[:, -2:], atol=8e-5, rtol=8e-5)
        for step in range(3):
            token = after.logits[:, -1:].argmax(-1)
            expected[row].append(token.item())
            if step < 2:
                after = model(token, cache=after.cache, use_cache=True)

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=16, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    text = list(range(1, 20))
    engine.submit("text", text, max_new_tokens=1)
    while not engine.step():
        pass
    shared = tuple(engine._prefix.values())
    assert shared
    for row, (prompt, kwargs) in enumerate(zip(ids, media, strict=True)):
        engine.submit(row, prompt[0].tolist(), processor_inputs=kwargs, max_new_tokens=3)
    global_pixels.zero_()
    local_pixels.zero_()
    events = engine.step()
    left, right = (engine._active[key] for key in (0, 1))
    assert {id(page) for page in left.pages}.isdisjoint(map(id, right.pages))
    assert all(all(page is not old for old in shared) for req in (left, right) for page in req.pages)
    events += engine.step() + engine.step()
    actual = defaultdict(list)
    for request, token, done in events:
        actual[request].append(token)
        assert done == (len(actual[request]) == 3)
    assert actual == expected


def test_released_checkpoint_geometry_and_legacy_architecture():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_inspection import resolve_config
    from gptqmodel_torch.deepseek_ocr2 import StandaloneDeepseekOcr2

    legacy = {"model_type": "deepseek_vl_v2", "architectures": ["DeepseekOCR2ForCausalLM"]}
    resolved = resolve_config(legacy)
    assert resolved.model_type == "deepseek_ocr2"
    assert resolve_config(legacy | {"architectures": ["DeepseekVLV2ForCausalLM"]}).model_type == "deepseek_vl_v2"
    config = resolved.config | {
        "language_config": {"use_mla": False, "hidden_size": 1280},
        "vision_config": {"model_name": "deepencoderv2", "image_size": 1024},
        "projector_config": {"projector_type": "linear", "input_dim": 896, "n_embed": 1280},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64},
    }
    with torch.device("meta"):
        model = StandaloneDeepseekOcr2(config)
    shapes, projections = _source_shapes(model)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (len(shapes), len(projections)) == (2707, 2196)
    assert digest == "2b55964e517b2239d1118aee0b1c62a798422340edab46b51b3673a3b91e4282"
