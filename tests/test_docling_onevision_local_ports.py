# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers
from native_parity_naming import align_state
from PIL import Image

from gptqmodel.models.definitions.granite_docling import GraniteDoclingQModel
from gptqmodel.models.definitions.llava_onevision1_5 import LlavaOnevision15QModel
from gptqmodel.models.ports.granite_docling import GraniteDoclingImageProcessor


def configuration(family, *, fine=True):
    text = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    vision = {"hidden_size": 16, "out_hidden_size": 32, "intermediate_size": 32, "patch_size": 2}
    kwargs = {"text_config": text, "vision_config": vision, "image_token_id": 97, "pad_token_id": 0}
    if family == "GraniteDocling":
        vision.update(
            num_attention_heads=4,
            num_hidden_layers=2,
            deepstack_visual_indexes=[0],
            scale_factor=2,
            use_fine_route=fine,
            image_size=8,
        )
        kwargs.update(density_router_hidden_size=4 if fine else None)
    else:
        text["head_dim"] = 8
        vision.update(depth=2, num_heads=2, spatial_merge_size=2)
        kwargs["video_token_id"] = 98
    return kwargs


def owner(family):
    return GraniteDoclingQModel if family == "GraniteDocling" else LlavaOnevision15QModel


def local_config(family, kwargs):
    import importlib

    name = owner(family).loader.config_class
    mod, cls = name.rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)(**kwargs)


def _matching_granite_docling_pair(dtype=torch.float32, **overrides):
    kwargs = configuration("GraniteDocling", fine=True)
    kwargs.update(overrides)
    with torch.random.fork_rng():
        torch.manual_seed(384)
        upstream_config = transformers.GraniteDoclingConfig(**kwargs)
        upstream_config._attn_implementation = "eager"
        upstream = transformers.GraniteDoclingForConditionalGeneration(
            upstream_config
        ).to(dtype).eval()
        local = owner("GraniteDocling").loader.build(
            local_config("GraniteDocling", kwargs), attn_implementation="eager"
        ).to(dtype).eval()
        state = upstream.state_dict()
        pairs, missing, unexpected = align_state(state, local.state_dict())
        assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
        local.load_state_dict({target: state[source] for source, target in pairs.items()}, strict=True)
    return upstream, local


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_granite_docling_position_embedding_matches_reference(dtype):
    upstream, local = _matching_granite_docling_pair(dtype=dtype)
    pixels = torch.randn(2, 2, 3, 8, 8).to(dtype)
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    with torch.inference_mode():
        expected = torch.cat(
            upstream.get_image_features(pixel_values=pixels, pixel_attention_mask=mask).pooler_output
        )
        actual = torch.cat(
            local.get_image_features(pixel_values=pixels, pixel_attention_mask=mask).pooler_output
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_granite_docling_zero_tile_router_matches_reference():
    upstream, local = _matching_granite_docling_pair()
    pixels = torch.randn(2, 2, 3, 8, 8)
    mask = torch.tensor([[1, 1], [0, 0]], dtype=torch.bool)
    with torch.inference_mode():
        expected = upstream.get_image_features(
            pixel_values=pixels, pixel_attention_mask=mask
        ).router_logits
        actual = local.get_image_features(
            pixel_values=pixels, pixel_attention_mask=mask
        ).router_logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_granite_docling_fine_route_uses_inclusive_threshold():
    upstream, local = _matching_granite_docling_pair(density_router_threshold=0.5)
    for model in (upstream, local):
        fc2 = model.model.density_router.fc2
        with torch.no_grad():
            fc2.weight.zero_()
            fc2.bias.zero_()
    pixels = torch.randn(2, 2, 3, 8, 8)
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    with torch.inference_mode():
        expected = upstream.model.predict_fine_route(pixels, mask)
        actual = local.model.predict_fine_route(pixels, mask)
    assert torch.equal(actual, expected)
    assert actual.tolist() == [True, True]


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize(
    "family,fine,video",
    [
        ("GraniteDocling", False, False),
        ("GraniteDocling", True, False),
        ("LlavaOnevision15", False, False),
        ("LlavaOnevision15", False, True),
    ],
)
def test_black_box_multimodal_logits_cache_generate_and_checkpoint(tmp_path, family, fine, video, backend):
    kw = configuration(family, fine=fine)
    upstream_config = getattr(transformers, family + "Config")(**kw)
    upstream_config._attn_implementation = backend
    with torch.random.fork_rng():
        torch.manual_seed(384)
        upstream = getattr(transformers, family + "ForConditionalGeneration")(upstream_config).eval()
        model = owner(family).loader.build(local_config(family, kw), attn_implementation=backend).eval()
        upstream_state = upstream.state_dict()
        pairs, missing, unexpected = align_state(upstream_state, model.state_dict())
        assert not missing and not unexpected, f"{family}: missing={missing} unexpected={unexpected}"
        model.load_state_dict(
            {target: upstream_state[source] for source, target in pairs.items()},
            strict=True,
        )
        if family == "GraniteDocling":
            pixels = torch.randn(2, 2, 3, 8, 8)
            media = {"pixel_values": pixels, "pixel_attention_mask": torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)}
            if fine:
                media["tile_fine_mask"] = torch.ones(2, dtype=torch.bool)
            n = 16 if fine else 4
            counts = (2 * n, n)
        else:
            pixels = torch.randn(16, 12)
            grid = torch.tensor([[1, 2, 4], [1, 4, 2]]) if not video else torch.tensor([[2, 2, 2], [1, 2, 4]])
            media = (
                {"pixel_values_videos": pixels, "video_grid_thw": grid}
                if video
                else {"pixel_values": pixels, "image_grid_thw": grid}
            )
            counts = (2, 2)
        ids = torch.tensor([[0] * (max(counts) - n) + [1] + [98 if video else 97] * n + [3, 4] for n in counts])
        mask = ids.ne(0).long()
        with torch.inference_mode():
            args = dict(input_ids=ids, attention_mask=mask, use_cache=True, **media)
            expected = upstream(**args)
            actual = model(**args)
            torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=2e-6)
            if fine:
                torch.testing.assert_close(actual.router_logits, expected.router_logits)
                assert torch.equal(
                    model.model.predict_fine_route(pixels, media["pixel_attention_mask"]),
                    upstream.model.predict_fine_route(pixels, media["pixel_attention_mask"]),
                )
            next_args = {
                "input_ids": torch.tensor([[7], [8]]),
                "attention_mask": torch.cat((mask, mask[:, -1:]), dim=1),
            }
            torch.testing.assert_close(
                model(**next_args, cache=actual.cache).logits, upstream(**next_args, cache=expected.cache).logits
            )
            generated = upstream.generate(
                ids,
                attention_mask=mask,
                **media,
                max_new_tokens=3,
                num_beams=2 if fine or video else 1,
                do_sample=False,
            )
            assert torch.equal(
                model.generate(
                    ids,
                    attention_mask=mask,
                    **media,
                    max_new_tokens=3,
                    num_beams=2 if fine or video else 1,
                    do_sample=False,
                ),
                generated,
            )
            model.save(tmp_path)
            restored = owner(family).loader.load(tmp_path, attn_implementation=backend)
            torch.testing.assert_close(restored(**args).logits, actual.logits, atol=0, rtol=0)


def test_granite_docling_tile_pixels_batch_padding_and_token_counts():
    import numpy as np

    pages = [
        [Image.fromarray(np.random.default_rng(w).integers(0, 255, (h, w, 3), dtype=np.uint8))]
        for h, w in [(8, 16), (8, 8), (20, 16)]
    ]
    args = {"max_patches": 4, "size": {"height": 8, "width": 8}}
    expected = transformers.GraniteDoclingImageProcessor(**args)(pages, return_tensors="pt", fine_route=True)
    actual = GraniteDoclingImageProcessor(**args)(pages, return_tensors="pt", fine_route=True)
    assert actual.rows == expected.rows and actual.cols == expected.cols
    for k in ["pixel_attention_mask", "tile_fine_mask", "pixel_values"]:
        torch.testing.assert_close(actual[k], expected[k], rtol=0, atol=0)


@pytest.mark.parametrize("family", ["GraniteDocling", "LlavaOnevision15"])
def test_public_plain_awq_pack_reload_multimodal_checkpoint(tmp_path, family):
    from tokenizers import Tokenizer, models, pre_tokenizers

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.models.ports.granite_docling import GraniteDoclingProcessor
    from gptqmodel.models.ports.llava_onevision1_5.processing import LlavaOnevision15Processor
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    from gptqmodel.models.ports.runtime import TokenizersBackend
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization import AWQConfig

    granite = family == "GraniteDocling"
    cls = owner(family)
    config = local_config(family, configuration(family))
    src = tmp_path / "source"
    model = cls.loader.build(config, attn_implementation="eager")
    model.save(src)
    image_token = "<image>" if granite else "<|image_pad|>"
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "doc": 3, image_token: 97, "<|video_pad|>": 98}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        image_token=image_token,
        video_token="<|video_pad|>",
        additional_special_tokens=[image_token, "<|video_pad|>"],
    )
    template = (
        "{% for m in messages %}{% for a in m.content %}{% if a.type == 'image' %}"
        + image_token
        + "{% else %} doc{% endif %}{% endfor %}{% endfor %}"
    )
    tok.chat_template = template
    tok.save(src)
    if granite:
        proc = GraniteDoclingProcessor(
            GraniteDoclingImageProcessor(size={"width": 8, "height": 8}, max_patches=1),
            tok,
            image_seq_len=4,
            chat_template=template,
        )
    else:
        args = {
            "patch_size": 2,
            "merge_size": 2,
            "temporal_patch_size": 1,
            "size": {"shortest_edge": 64, "longest_edge": 64},
        }
        proc = LlavaOnevision15Processor(
            image_processor=Qwen2VLImageProcessor(**args),
            video_processor=Qwen2VLVideoProcessor(**args, fps=7.0),
            tokenizer=tok,
            chat_template=template,
        )
    proc.save(src)
    if not granite:
        assert cls.loader.load_processor(src, config=config).video_processor.fps == 7.0
    from safetensors.torch import load_file, save_file

    weights = load_file(src / "model.safetensors")
    if granite:
        weights["mtp.layers.0.eh_proj.weight"] = torch.full((4, 4), 0.125)
    else:

        def released_key(key):
            if key.startswith("model.visual."):
                key = (
                    key.removeprefix("model.")
                    .replace("visual.cls_embeddings.", "visual.")
                    .replace("merger.norm.", "merger.ln_q.")
                )
                return key.replace("merger.linear_fc1.", "merger.mlp.0.").replace(
                    "merger.linear_fc2.", "merger.mlp.2."
                )
            return key.replace("model.language_model.", "model.")

        weights = {released_key(k): v for k, v in weights.items()}
    save_file(weights, src / "model.safetensors", metadata={"format": "pt"})
    if not granite:
        import json

        config_file = src / "config.json"
        metadata = json.loads(config_file.read_text())
        metadata["vision_config"]["model_type"] = "rice_vit"
        config_file.write_text(json.dumps(metadata))
        original = cls.loader.load(src, attn_implementation="eager")
        for name, weight in model.state_dict().items():
            torch.testing.assert_close(original.state_dict()[name], weight, rtol=0, atol=0)
    wrap = GPTQModel.load(
        str(src),
        quantization=AWQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    picture = Image.new("RGB", (8, 8), (95, 128, 186))
    convo = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "doc"}]}]
    wrap.quantize(CalibrationConfig(dataset=[convo, convo], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    prefix = "model.text_model" if granite else "model.language_model"
    targets = {name for name, m in wrap.model.named_modules() if isinstance(m, AwqTorchLinear)}
    assert len(targets) == 14 and all(name.startswith(prefix + ".layers.") for name in targets)
    out = tmp_path / "packed"
    wrap.save(str(out))
    if granite:
        assert any("mtp.layers.0.eh_proj.weight" in load_file(file) for file in out.glob("*.safetensors"))
    restored = GPTQModel.load(
        str(out), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    with torch.inference_mode():
        inputs = proc(images=[[picture]], text=[image_token + " doc"], return_tensors="pt")
        expected = wrap.model(**inputs).logits
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(restored.model(**inputs).logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["GraniteDocling", "LlavaOnevision15"])
@torch.no_grad()
def test_prompt_rows_cannot_split_an_image(family):
    model = owner(family).loader.build(local_config(family, configuration(family, fine=False)), attn_implementation="eager").eval()
    if family == "GraniteDocling":
        media = {"pixel_values": torch.randn(2, 2, 3, 8, 8),
                 "pixel_attention_mask": torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)}
        total = 12
    else:
        media = {"pixel_values": torch.randn(16, 12), "image_grid_thw": torch.tensor([[1, 2, 4], [1, 4, 2]])}
        total = 4
    ids = torch.tensor([[97] * total, [1] * total])
    assert model(input_ids=ids, use_cache=False, **media).logits.isfinite().all()
    ids[0, -1], ids[1, 0] = 1, 97
    with pytest.raises(ValueError, match="placeholder count"):
        model(input_ids=ids, use_cache=False, **media)
