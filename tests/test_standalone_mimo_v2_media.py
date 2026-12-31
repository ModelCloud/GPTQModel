# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Validate dense media tensor ownership and private paged MiMo prefills."""

import json
from collections import defaultdict

import pytest
import torch
from datashoal import SafeTensors
from torch.nn import functional as F

from gptqmodel_torch import KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import _checkpoint_index, _source_shapes, quantize_checkpoint
from gptqmodel_torch.llama import decoder_class
from gptqmodel_torch.mimo_v2_media import _VisionAttn


@pytest.fixture(scope="module", params=("gemm", "gptq_v2", "calibrated"))
def media_checkpoint(request, tmp_path_factory):
    source = tmp_path_factory.mktemp("mimo-media")
    config = {
        "model_type": "mimo_v2", "architectures": ["MiMoV2ForCausalLM"], "attention_projection_layout": "fused_qkv",
        "num_hidden_layers": 2, "vocab_size": 64, "hidden_size": 32, "intermediate_size": 32,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "v_head_dim": 8,
        "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1], "sliding_window_size": 4,
        "partial_rotary_factor": 0.5, "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "vision_model_type": "mimovl", "image_token_id": 61, "video_token_id": 62,
        "processor_config": {"image_token_id": 61, "video_token_id": 62, "audio_token_id": 63},
        "vision_config": {
            "depth": 4, "fullatt_block_indexes": [0, 3], "vit_window_attn_types": [-1, 0, 1, -1],
            "hidden_size": 16, "out_hidden_size": 32, "intermediate_size": 32, "in_chans": 1,
            "num_heads": 2, "num_key_value_heads": 1, "qk_channels": 8, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2, "visual_token_window_size": 2, "use_sink": True,
        },
        "audio_config": {
            "audio_channels": 2, "speech_vocab_size": "16-8", "speech_zeroemb_idx": "15-7", "group_size": 4,
            "input_local_dim": 16, "input_local_layers": 2, "input_local_attn_heads": 2,
            "input_local_intermediate_size": 32, "out_hidden_size": 32,
        },
    }
    packed_config = config | {"quantization_config": {
        "quant_method": "awq", "checkpoint_format": "gemm", "group_size": 16,
        "bits": 4, "version": "gemm", "zero_point": True,
    }}
    with torch.device("meta"):
        model = decoder_class(packed_config)(packed_config)
    shapes, _ = _source_shapes(model)
    rng = torch.Generator().manual_seed(404)
    weights = {name: (torch.randn(shape, generator=rng) * 0.1).bfloat16() for name, shape in shapes.items()}
    for name in {"visual.patch_embed.proj.weight", "audio_encoder.projection.mlp.2.weight", "speech_embeddings.1.weight"}:
        assert name in weights
    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", weights)
    destination = source / "packed"
    calibration = {"calibration_data": [[3, 7, 13, 5, 11], [9, 4, 2, 8, 19]], "desc_act": True} if request.param == "calibrated" else {}
    quantize_checkpoint(
        source, destination, group_size=16, checkpoint_format="gptq_v2" if calibration else request.param, **calibration,
    )
    packed = _checkpoint_index(destination).refs
    assert "model.layers.0.self_attn.fused_qkv.qweight" in packed
    for name in (key for key in weights if key.startswith(("visual.", "audio_encoder.", "speech_embeddings."))):
        tensor = packed[name].load()
        assert tensor.dtype == weights[name].dtype and torch.equal(tensor, weights[name])
    saved_config = json.loads((destination / "config.json").read_text())
    assert saved_config["processor_config"] == config["processor_config"]
    assert saved_config["quantization_config"]["desc_act"] is bool(calibration)
    return destination


def _tokens(dispatch, count, first=(), *, steps=9):
    outputs = defaultdict(list)
    done = set()
    events = first
    for _ in range(steps):
        for request, token, last in events:
            if isinstance(token, Exception):
                raise token
            outputs[request].append(token)
            if last:
                done.add(request)
        if len(done) == count:
            return dict(outputs)
        events = dispatch.step()
    raise AssertionError("Unfinished requests")


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
)])
@torch.inference_mode()
def test_mimo_media_checkpoint_and_private_dispatch(media_checkpoint, device):
    model = load_checkpoint(media_checkpoint, device=device)
    rng = torch.Generator().manual_seed(806)
    raw = {
        "pixel_values": torch.randn(24, 8, generator=rng).to(device),
        "image_grid_thw": torch.tensor([[1, 4, 6]], device=device),
        "video_pixel_values": torch.randn(16, 8, generator=rng).to(device),
        "video_grid_thw": torch.tensor([[2, 2, 4]], device=device),
        "audio_codes": torch.arange(14, device=device).reshape(7, 2) % 8,
    }
    prompt = [3, *([61] * 6), 4, *([62] * 4), 63, 63, 7]
    ids = torch.tensor([prompt], device=device)
    prepared = {
        "image_embeds": model.visual(raw["pixel_values"], raw["image_grid_thw"]),
        "video_embeds": model.visual(raw["video_pixel_values"], raw["video_grid_thw"]),
        "audio_embeds": model.audio_encoder(model.speech_embeddings, raw["audio_codes"]),
    }
    direct = model(ids, **raw).logits
    torch.testing.assert_close(direct, model(ids, **prepared).logits, rtol=0, atol=0)
    opposite = raw | {"pixel_values": -raw["pixel_values"], "audio_codes": raw["audio_codes"].flip(0)}
    other = model(ids, **opposite).logits[:, -1]
    assert not torch.equal(direct[:, -1], other)

    alone = {}
    for request, payload in (("a", raw), ("b", opposite)):
        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatcher.submit(request, prompt, processor_inputs=payload, max_new_tokens=2)
        alone.update(_tokens(dispatcher, 1))

    traces, pages = [], []

    def prefill_trace(_, _args, kwargs, output):
        if "pixel_values" in kwargs:
            traces.append(output.logits[:, -1].clone())
            pages.append(tuple(kwargs["cache"].requests[0].pages))

    handle = model.register_forward_hook(prefill_trace, with_kwargs=True)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    payload = {name: value.clone() for name, value in raw.items()}
    dispatcher.submit("a", prompt, processor_inputs=payload, max_new_tokens=2)
    payload["pixel_values"].copy_(opposite["pixel_values"])
    payload["audio_codes"].copy_(opposite["audio_codes"])
    first = dispatcher.step()
    dispatcher.submit("b", prompt, processor_inputs=payload, max_new_tokens=2)
    assert _tokens(dispatcher, 2, first) == alone
    handle.remove()
    assert len(traces) == 2
    torch.testing.assert_close(traces[0], direct[:, -1], atol=0, rtol=0)
    torch.testing.assert_close(traces[1], other, atol=0, rtol=0)
    assert all(pages) and not ({id(page) for page in pages[0]} & {id(page) for page in pages[1]})
    assert not dispatcher._prefix

    dispatcher.submit("text", prompt, max_new_tokens=1)
    assert len(_tokens(dispatcher, 1, steps=len(prompt) + 1)["text"]) == 1
    prefix_pages = tuple(dispatcher._prefix.values())
    assert prefix_pages
    handle = model.register_forward_hook(prefill_trace, with_kwargs=True)
    dispatcher.submit("media", prompt, processor_inputs=raw, max_new_tokens=1)
    assert _tokens(dispatcher, 1)["media"] == alone["a"][:1]
    handle.remove()
    assert not ({id(page) for page in prefix_pages} & {id(page) for page in pages[-1]})
    torch.testing.assert_close(traces[-1], direct[:, -1], atol=0, rtol=0)

    cached = model(ids, use_cache=True, **raw)
    with pytest.raises(ValueError, match="during prefill"):
        model(ids, cache=cached.cache, **raw)
    with pytest.raises(ValueError, match="placeholder tokens"):
        model(ids, image_embeds=prepared["image_embeds"][:-1])
    with pytest.raises(ValueError, match="grid volume must match"):
        model(ids, pixel_values=raw["pixel_values"], image_grid_thw=torch.tensor([[1, 4, 8]], device=device))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
)])
@torch.inference_mode()
def test_mimo_vision_window_tiles_preserve_first_key_bias(device):
    attn = _VisionAttn({"hidden_size": 16, "attn_heads": 2, "kv_heads": 1,
                                  "qk_channels": 8, "use_sink": True}, window=7).to(device)
    attn.sinks.copy_(torch.tensor([1.7, -2.0], device=device))
    rng = torch.Generator(device=device).manual_seed(73)
    q = torch.randn((1, 2, 273, 8), generator=rng, device=device)
    k, v = (torch.randn((1, 1, 273, 8), generator=rng, device=device) for _ in range(2))
    positions = torch.arange(273, device=device)
    distance = (positions[:, None] - positions).abs()
    bias = torch.zeros((1, 2, 273, 273), device=device)
    bias[..., 0] = attn.sinks[:, None]
    bias.masked_fill_(distance > 7, -torch.inf)
    expected = F.scaled_dot_product_attention(q, k.repeat(1, 2, 1, 1), v.repeat(1, 2, 1, 1), attn_mask=bias)
    torch.testing.assert_close(attn._attend_frame(q, k, v), expected, atol=1e-6, rtol=1e-5)
