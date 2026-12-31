# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Aria's transposed expert banks, shared vision path, and paged decoding."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig


def _source(path, layout):
    from safetensors.torch import save_file
    from transformers import AriaForConditionalGeneration

    from tests.test_aria_multimodal_port import image_processor, tiny_config

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1237)
        reference = AriaForConditionalGeneration(tiny_config()).half().eval()
    cfg = reference.config.to_dict()
    cfg["architectures"] = ["AriaForConditionalGeneration"]
    cfg["auto_map"] = {"AutoModelForCausalLM": "unavailable.CannotImport"}
    if layout != "current":
        cfg["text_config"].update(model_type="aria_moe_lm", moe_intermediate_size=32, intermediate_size=128)
        cfg["vision_config"]["model_type"] = "aria_vision_model"
    weights = {}
    for name, tensor in reference.state_dict().items():
        if layout != "current" and name.startswith("model.vision_tower.post_layernorm."):
            continue
        name = (
            name.replace("model.language_model.", "language_model.model.")
            .replace("model.vision_tower.", "vision_tower.")
            .replace("model.multi_modal_projector.", "multi_modal_projector.")
        )
        if name == "lm_head.weight":
            name = "language_model.lm_head.weight"
        if layout != "current":
            name = (
                name.replace("vision_tower.", "vision_tower.vision_model.")
                .replace("multi_modal_projector.layer_norm.", "multi_modal_projector.ln_ffn.")
                .replace("multi_modal_projector.feed_forward.", "multi_modal_projector.ffn.")
                .replace(".cross_attn.layer_norm_kv.", ".cross_attn.ln_kv.")
            )
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            if layout == "split":
                owner, _, proj = name.rpartition(".")
                for expert, bank in enumerate(tensor):
                    rows = bank.T
                    if proj == "gate_up_proj":
                        for key, part in zip(("gate_proj", "up_proj"), rows.chunk(2, dim=0), strict=True):
                            weights[f"{owner}.experts.{expert}.{key}.weight"] = part.contiguous()
                    else:
                        weights[f"{owner}.experts.{expert}.down_proj.weight"] = rows.contiguous()
                continue
            name = name.replace(".experts.gate_up_proj", ".experts.fc1.weight").replace(
                ".experts.down_proj", ".experts.fc2.weight",
            )
        weights[name] = tensor
    path.mkdir()
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shards = {}
    for i, name in enumerate(weights):
        shards.setdefault(i % 3, {})[name] = weights[name]
    mapping = {}
    for i, subset in shards.items():
        filename = f"model-{i+1:05d}-of-00003.safetensors"
        save_file(subset, path / filename)
        mapping.update(dict.fromkeys(subset, filename))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    image_processor().save(path)


@pytest.fixture(scope="module")
def aria_checkpoints(tmp_path_factory):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    root = tmp_path_factory.mktemp("aria")
    packed = {}
    for layout, fmt in [("current", "gemm"), ("legacy", "gptq_v2"), ("split", "gptq_v2")]:
        _source(root / layout, layout)
        packed[layout] = quantize_checkpoint(root / layout, root / (layout + "-int4"), group_size=16, checkpoint_format=fmt)
    return root, packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@torch.inference_mode()
def test_aria_image_logits_cache_dispatch_and_release_layouts(aria_checkpoints, device):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    _, packed = aria_checkpoints
    # Compare complete packed bytes between separately written released legacy layouts.
    fused = dict(checkpoint_tensors(packed["legacy"]))
    split = dict(checkpoint_tensors(packed["split"]))
    assert fused.keys() == split.keys()
    for name in fused:
        torch.testing.assert_close(fused[name], split[name], atol=0, rtol=0)

    model = load_checkpoint(packed["current"], device=device)
    oracle = GPTQModel.load(
        str(packed["current"]), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device=device), attn=EagerAttn(),
    ).model.eval()
    torch.manual_seed(617)
    pictures = torch.rand((3, 3, 16, 16)).to(device=device, dtype=torch.float16)
    vision = model.model.vision_tower
    patch_side = pictures.size(-1) // model.patch_size
    unmasked = torch.ones((1, patch_side, patch_side), device=device, dtype=torch.bool)
    assert torch.equal(vision(pictures[:1]), vision(pictures[:1], unmasked))
    masks = torch.ones((3, 16, 16), device=device, dtype=torch.bool)
    masks[0, :, 8:] = False
    masks[1, 8:, :] = False
    ids = torch.tensor([[1, 9, 9, 9, 9, 5, 8]], device=device)
    ids_two = torch.tensor([[1, 9, 9, 9, 9, 4, 9, 9, 9, 9, 5]], device=device)

    greedy = {}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    events = defaultdict(list)
    for ident, (prompt, pixels, mask) in enumerate(((ids, pictures[:1], masks[:1]), (ids_two, pictures[1:], masks[1:]))):
        media = {"pixel_values": pixels, "pixel_mask": mask}
        actual = model(prompt, **media, use_cache=True)
        expected = oracle(prompt, **media, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-3, rtol=2e-3)
        for layer, (key, val) in actual.cache.layers.items():
            reference = expected.cache.layers[layer]
            torch.testing.assert_close(key, reference.keys, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(val, reference.values, atol=2e-3, rtol=2e-3)

        greedy[ident] = []
        for _ in range(3):
            token = expected.logits[:, -1, :].argmax(-1, keepdim=True)
            greedy[ident].append(token.item())
            expected = oracle(token, cache=expected.cache, use_cache=True)
        engine.submit(ident, prompt[0].tolist(), processor_inputs=media, max_new_tokens=3)
        for req, token, _ in engine.step():
            events[req].append(token)
    for _ in range(10):
        for req, token, _ in engine.step():
            events[req].append(token)
    assert events == greedy

    changed = model(ids, pixel_values=-pictures[:1], pixel_mask=masks[:1]).logits
    before = model(ids, pixel_values=pictures[:1], pixel_mask=masks[:1]).logits
    assert not torch.equal(changed, before)
    for layout in ("legacy", "split", "current"):
        other = load_checkpoint(packed[layout], device=device)
        logits = other(ids, pixel_values=pictures[:1], pixel_mask=masks[:1]).logits
        if layout == "legacy":
            legacy_logits = logits
        else:
            torch.testing.assert_close(logits, legacy_logits if layout == "split" else before, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@torch.inference_mode()
def test_aria_text_matches_multimodal_decoder_and_rotary_cache(aria_checkpoints, tmp_path, device):
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    root, packed = aria_checkpoints
    multimodal = load_checkpoint(packed["current"], device=device)
    src = tmp_path / "source"
    src.mkdir()
    config = json.loads((root / "current" / "config.json").read_text())
    text_config = config["text_config"] | {"architectures": ["AriaTextForCausalLM"]}
    (src / "config.json").write_text(json.dumps(text_config))
    base = "language_model."
    tensors = {
        name.removeprefix(base): weight.contiguous()
        for name, weight in checkpoint_tensors(root / "current")
        if name.startswith(base)
    }
    save_file(tensors, src / "model.safetensors")
    text = load_checkpoint(quantize_checkpoint(src, tmp_path / "packed", group_size=16), device=device)
    ids = torch.tensor([[1, 8, 5, 4, 7, 8, 6]], device=device)
    expected = multimodal(ids).logits
    torch.testing.assert_close(text(ids).logits, expected, atol=0, rtol=0)
    prefix = text(ids[:, :-2], use_cache=True)
    pushed = text(ids[:, -2:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(pushed.logits, expected[:, -2:], atol=2e-3, rtol=2e-3)
    for layer in pushed.cache.layers.values():
        assert layer[0].size(-2) == ids.size(1)


@pytest.mark.parametrize(("vision_kind", "text_kind", "digest"), [
    ("idefics3_vision", "aria_text", "b3938d529004d1c2220515b759358bf9f2eb92fc8f2bc4eebd4a3d4313091b2e"),
    ("aria_vision_model", "aria_moe_lm", "4fb6705e0a7a5d117651dd697dff815643e0775d86ef2c2138124c46aea4b8eb"),
])
def test_released_aria_canonical_shapes(vision_kind, text_kind, digest):
    from gptqmodel_torch.aria import StandaloneAria
    from gptqmodel_torch.checkpoint import _source_shapes

    config = {
        "model_type": "aria",
        "vision_config": {"model_type": vision_kind},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
        "text_config": {
            "model_type": text_kind, "hidden_size": 2560, "intermediate_size": 1664, "moe_intermediate_size": 1664,
            "num_attention_heads": 20, "num_key_value_heads": 20, "num_hidden_layers": 28,
            "moe_num_experts": 64, "moe_topk": 6, "vocab_size": 100352,
        },
    }
    with torch.device("meta"):
        model = StandaloneAria(config)
    shapes, projections = _source_shapes(model)
    assert len(projections) == 5572
    # The published inventory pins the original checkpoint spelling.
    shapes = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in shapes.items()}
    observed = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert observed == digest


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_aria_legacy_reduction_preserves_bf16_slot_sum(device):
    from gptqmodel_torch.mixtral import apply_experts

    tokens = torch.ones((1, 2), dtype=torch.bfloat16, device=device)
    routed = torch.tensor([[0, 1, 2]], device=device)
    weights = torch.full((1, 3), 0.25, dtype=tokens.dtype, device=device)
    out = apply_experts(tokens, (lambda x: 8192 * x, lambda x: 4 * x, lambda x: -8192 * x),
                        routed, weights, reduction="slot_sum")
    torch.testing.assert_close(out, tokens, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@torch.inference_mode()
def test_aria_vision_projector_preserves_bf16_probability_rounding(device):
    from types import SimpleNamespace

    from gptqmodel.models.ports.aria import _CrossAttn
    from gptqmodel_torch.aria import _VisionCrossAttn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        expected = _CrossAttn(SimpleNamespace(hidden_size=128, attn_heads=16))
        actual = _VisionCrossAttn(128, 16)
        actual.load_state_dict(expected.state_dict())
        queries = torch.randn((2, 19, 128))
        patches = torch.randn((2, 95, 128))
    expected.to(device=device, dtype=torch.bfloat16).eval()
    actual.to(device=device, dtype=torch.bfloat16).eval()
    queries = queries.to(device=device, dtype=torch.bfloat16)
    patches = patches.to(device=device, dtype=torch.bfloat16)
    mask = torch.arange(patches.size(1), device=device)[None, :] >= torch.tensor([[37], [81]], device=device)
    torch.testing.assert_close(actual(queries, patches, mask), expected(queries, patches, mask), atol=0, rtol=0)
