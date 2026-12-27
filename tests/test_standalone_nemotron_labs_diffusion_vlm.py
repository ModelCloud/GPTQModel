# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.nemotron_labs_diffusion_vlm import StandaloneNemotronLabsDiffusionVLM
from tests.test_torch_diffusion_dispatch import _drain


class _DenseSource(StandaloneNemotronLabsDiffusionVLM):
    dense_projections = True


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    directory = tmp_path_factory.mktemp("nemotron-labs-vlm")
    config = {
        "model_type": "nemotron_labs_diffusion_vlm",
        "architectures": ["NemotronLabsDiffusionVLMModel"],
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "mask_token_id": 47,
        "rms_norm_eps": 1e-5,
        "vision_config": {
            "model_type": "pixtral", "hidden_size": 32, "num_attention_heads": 4,
            "num_hidden_layers": 2, "intermediate_size": 64, "patch_size": 2,
            "image_size": 16, "hidden_act": "silu",
        },
    }
    torch.manual_seed(417)
    model = _DenseSource(config).eval()
    with torch.no_grad():
        model.diffusion_head.weight[model.mask_token_id].zero_()
    (directory / "config.json").write_text(json.dumps(config))
    save_file({model.checkpoint_export_key(name): tensor for name, tensor in model.state_dict().items()},
              directory / "model.safetensors")
    return directory


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_nemotron_vlm_prepared_inputs_and_dispatch(source, tmp_path, fmt, device, monkeypatch):
    directory = quantize_checkpoint(source, tmp_path / fmt, group_size=16, checkpoint_format=fmt)
    names = dict(checkpoint_tensors(directory))
    assert "encoder.layers.0.self_attn.q.qweight" in names
    assert "encoder.vision_tower.transformer.layers.0.self_attn.q.weight" in names
    assert "encoder.multi_modal_projector.linear_1.weight" in names
    assert "diffusion_head.weight" in names
    model = load_checkpoint(directory, dtype=torch.float32, device=device)

    ids = torch.tensor([[1, 19, 19, 19, 19, 11, 13]], device=device)
    pixels = torch.linspace(-2.0, 2.0, 2 * 3 * 8 * 8, device=device).reshape(2, 3, 8, 8)
    sizes = torch.tensor([[4, 8], [8, 4]])
    features = model.get_image_features(pixels, sizes)
    assert features.shape == (4, 32)
    embeds = model.encoder.token_embedding(ids)
    embeds[ids == 19] = features
    media = {"pixel_values": pixels, "image_sizes": sizes}
    expected = model(inputs_embeds=embeds).logits
    torch.testing.assert_close(model(ids, **media).logits, expected, atol=0, rtol=0)
    assert not torch.equal(model(ids, pixel_values=pixels.flip(0), image_sizes=sizes).logits, expected)
    sequence = ids
    for _ in range(3):
        next_token = model(sequence, **media, diffusion_lm=False).logits[:, -1].argmax(-1, keepdim=True)
        sequence = torch.cat((sequence, next_token), dim=-1)
    causal_tokens, causal_nfe = model.ar_generate(ids, max_new_tokens=3, **media)
    assert torch.equal(causal_tokens, sequence) and causal_nfe == 3

    cached = model(ids, use_cache=True, **media).cache
    assert cached.get_seq_length() == ids.size(1)
    with pytest.raises(ValueError, match="during prompt prefill"):
        model(ids, cache=cached, **media)
    with pytest.raises(ValueError, match="same request rows"):
        model(torch.tensor([[19, 19, 19], [19, 2, 3]], device=device), **media)
    with pytest.raises(ValueError, match="pixel_values and image_sizes"):
        model.generate(ids, max_new_tokens=4, block_length=2, pixel_values=pixels)

    calls = []
    forward = model.forward

    def trace(input_ids, *args, **kwargs):
        calls.append((input_ids.clone(), kwargs.get("use_cache", False), kwargs.get("pixel_values") is not None))
        return forward(input_ids, *args, **kwargs)

    monkeypatch.setattr(model, "forward", trace)
    options = {"block_length": 2, "steps": 6, "shift_logits": True, "causal_context": True}
    image_ids, nfe = model.generate(ids, max_new_tokens=4, **media, **options)
    assert nfe == sum(not commit for _, commit, _ in calls)
    assert sum(has_image for _, _, has_image in calls) == 1
    assert (calls[1][0] == model.mask_token_id).all()
    text_ids, _ = model.generate(ids, max_new_tokens=4, **options)

    reversed_media = media | {"pixel_values": pixels.flip(0)}
    reversed_ids, _ = model.generate(ids, max_new_tokens=4, **options, **reversed_media)
    engine = model.continuous_dispatch(page_size=2, generation_kwargs=options)
    engine.submit("text", ids[0], max_new_tokens=4)
    _drain(engine, 1)
    calls.clear()
    engine.submit("text", ids[0], max_new_tokens=4)
    engine.submit("image", ids[0], max_new_tokens=4, processor_inputs=media)
    engine.submit("other", ids[0], max_new_tokens=4, processor_inputs=reversed_media)
    events = _drain(engine, 3)
    assert sum(has_image for _, _, has_image in calls) == 2
    assert all(input_ids.size(1) == 2 or has_image for input_ids, _, has_image in calls)
    for request, result in (("text", text_ids), ("image", image_ids), ("other", reversed_ids)):
        assert [token for name, token, _ in events if name == request] == result[0, ids.size(1):].tolist()


def test_nemotron_vlm_release_layout(source):
    config = json.loads((source / "config.json").read_text())
    config.update(
        vocab_size=131073, hidden_size=4096, intermediate_size=14336, num_hidden_layers=34,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, mask_token_id=100,
        quantization_config={"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
    )
    config["vision_config"].update(
        hidden_size=1024, num_attention_heads=16, num_hidden_layers=24, intermediate_size=4096,
        patch_size=14, image_size=1540,
    )
    with torch.device("meta"):
        model = StandaloneNemotronLabsDiffusionVLM(config)
    shapes, projections = _source_shapes(model)

    # Runtime leaves are canonical; the released checkpoint keeps
    # ``embed_tokens``/``*_proj``. Map back so the pinned digest stays a
    # released-layout inventory.
    release = {}
    for name, shape in shapes.items():
        key = model.checkpoint_export_key(name)
        if key == "encoder.token_embedding.weight":
            key = "encoder.embed_tokens.weight"
        elif key.startswith("encoder.vision_tower."):
            for canonical, released in (
                (".self_attn.q.", ".attention.q_proj."),
                (".self_attn.k.", ".attention.k_proj."),
                (".self_attn.v.", ".attention.v_proj."),
                (".self_attn.out.", ".attention.o_proj."),
                (".feed_forward.gate.", ".feed_forward.gate_proj."),
                (".feed_forward.up.", ".feed_forward.up_proj."),
                (".feed_forward.down.", ".feed_forward.down_proj."),
            ):
                key = key.replace(canonical, released)
        elif key.startswith("encoder.layers."):
            for canonical, released in (
                (".self_attn.q.", ".self_attn.q_proj."),
                (".self_attn.k.", ".self_attn.k_proj."),
                (".self_attn.v.", ".self_attn.v_proj."),
                (".self_attn.out.", ".self_attn.o_proj."),
                (".mlp.gate.", ".mlp.gate_proj."),
                (".mlp.up.", ".mlp.up_proj."),
                (".mlp.down.", ".mlp.down_proj."),
            ):
                key = key.replace(canonical, released)
        release[key] = shape
    assert len(release) == 531 and len(projections) == 238
    layout = json.dumps(release, sort_keys=True, separators=(",", ":")).encode()
    # nvidia/Nemotron-Labs-Diffusion-VLM-8B at adca93d16471c1e07d594ae444d23e1876f6b365.
    assert hashlib.sha256(layout).hexdigest() == "f433c5d404cda98f5dd76853e44d34195ce9f7bfba53d58b9573b98886acfe7a"


def test_nemotron_vlm_sequential_gptq_uses_prepared_media(source, tmp_path, monkeypatch):
    ids = torch.tensor([[1, 19, 19, 19, 19, 11, 13]])
    pixels = torch.linspace(-2.0, 2.0, 2 * 3 * 8 * 8).reshape(2, 3, 8, 8)
    sizes = torch.tensor([[4, 8], [8, 4]])
    media = {"pixel_values": pixels, "image_sizes": sizes}
    calls = []
    media_embeddings = StandaloneNemotronLabsDiffusionVLM.media_embeddings

    def collect(model, input_ids, pixel_values, image_sizes):
        output = media_embeddings(model, input_ids, pixel_values, image_sizes)
        calls.append(output)
        return output

    monkeypatch.setattr(StandaloneNemotronLabsDiffusionVLM, "media_embeddings", collect)
    directory = quantize_checkpoint(
        source, tmp_path / "calibrated", group_size=16, checkpoint_format="gptq_v2",
        calibration_data=[{"input_ids": ids, **media}, [[1, 23, 13, 2]]], desc_act=True,
    )
    assert len(calls) == 1
    exported = json.loads((directory / "quantize_config.json").read_text())
    assert exported["true_sequential"] and exported["desc_act"]
    model = load_checkpoint(directory, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(calls[0], model.media_embeddings(ids, **media), atol=0, rtol=0)
    dense = dict(checkpoint_tensors(source))
    packed = dict(checkpoint_tensors(directory))
    for name in ("encoder.vision_tower.patch_conv.weight", "encoder.multi_modal_projector.linear_1.weight",
                 "diffusion_head.weight"):
        torch.testing.assert_close(dense[name], packed[name], atol=0, rtol=0)
    assert packed["encoder.layers.1.self_attn.out.g_idx"].shape == (32,)
