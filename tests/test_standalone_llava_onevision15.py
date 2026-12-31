# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise OneVision's released layout and isolated media KV paths."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.ports.llava_onevision1_5.configuration import LlavaOnevision15Config
from gptqmodel.models.ports.llava_onevision1_5.modeling import LlavaOnevision15ForConditionalGeneration
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_docling_onevision_local_ports import configuration
from tests.test_standalone_beam import unpack_weights


def _publisher_name(name):
    if name.startswith("model.visual."):
        return (
            name.removeprefix("model.").replace("visual.cls_embeddings.", "visual.")
            .replace("merger.norm.", "merger.ln_q.")
            .replace("merger.linear_fc1.", "merger.mlp.0.")
            .replace("merger.linear_fc2.", "merger.mlp.2.")
        )
    return name.replace("model.language_model.", "model.")


def _trace(model, ids, media):
    prefill = model(ids, **media, use_cache=True)
    out = prefill
    tokens = []
    for _ in range(3):
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        out = model(token, cache=out.cache, use_cache=True)
    return prefill, out.logits, tokens


def _onevision_source(tmp_path, device, *, publisher_names=False):
    options = configuration("LlavaOnevision15")
    options["vision_config"]["intermediate_size"] = 29
    config = LlavaOnevision15Config(**options, tie_word_embeddings=False, eos_token_id=None)
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(191)
        reference = LlavaOnevision15ForConditionalGeneration(config).eval()
        reference.model.visual.cls_embeddings.class_pos_emb.normal_(std=0.5)
        pixels, frames = torch.randn(8, 12, device=device), torch.randn(16, 12, device=device)

    source = tmp_path / "source"
    source.mkdir()
    config.architectures = ["LlavaOnevision1_5ForConditionalGeneration"]
    config.to_json_file(source / "config.json")
    tensors = reference.state_dict()
    if publisher_names:
        tensors = {_publisher_name(name): value for name, value in tensors.items()}
    save_file(tensors, source / "model.safetensors")

    ids = torch.tensor([[1, 5, 6, 7, 97, 97, 98, 98, 98, 98, 9]], device=device)
    media = {
        "pixel_values": pixels, "image_grid_thw": torch.tensor([[1, 2, 4]], device=device),
        "pixel_values_videos": frames, "video_grid_thw": torch.tensor([[2, 4, 2]], device=device),
    }
    return source, reference, ids, media


@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_packed_onevision_images_video_cache_and_dispatch(tmp_path, device, kind):
    source, reference, ids, media = _onevision_source(tmp_path, device, publisher_names=kind == "gemm")

    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 14
    for name, weight in reference.state_dict().items():
        if name.startswith("model.visual."):
            torch.testing.assert_close(tensors[name], weight, atol=0, rtol=0)
    reference.load_state_dict(unpack_weights(tensors, kind, 16, torch.float32))
    reference.to(device)
    model = load_checkpoint(packed, dtype=torch.float32, device=device)

    text = torch.tensor([[1, 5, 6, 7]], device=device)
    pixels, frames = media["pixel_values"], media["pixel_values_videos"]
    image_grid, video_grid = media["image_grid_thw"], media["video_grid_thw"]
    other = {**media, "pixel_values": -pixels, "pixel_values_videos": frames.flip(0)}
    batched = {key: torch.cat((value, other[key])) for key, value in media.items()}
    together = model(ids.repeat(2, 1), **batched).logits
    torch.testing.assert_close(together, reference(ids.repeat(2, 1), **batched).logits, atol=4e-6, rtol=4e-5)
    assert (together[0] - together[1]).abs().max().item() > 1e-4
    expected = {}
    for name, prompt, options in (("first", ids, media), ("second", ids, other), ("text", text, {})):
        initial, last, tokens = _trace(reference, prompt, options)
        got, cached, _ = _trace(model, prompt, options)
        torch.testing.assert_close(got.logits, initial.logits, atol=4e-6, rtol=4e-5)
        torch.testing.assert_close(cached, last, atol=4e-6, rtol=4e-5)
        if options:
            torch.testing.assert_close(
                model.get_image_features(options["pixel_values"], image_grid),
                torch.cat(initial.image_outputs.pooler_output), atol=4e-6, rtol=4e-5,
            )
            torch.testing.assert_close(
                model.get_video_features(options["pixel_values_videos"], video_grid),
                torch.cat(initial.video_outputs.pooler_output), atol=4e-6, rtol=4e-5,
            )
        expected[name] = tokens

    with pytest.raises(ValueError, match="complete spatial merge blocks"):
        model(ids, **{**media, "image_grid_thw": torch.tensor([[1, 1, 8]])})
    with pytest.raises(ValueError, match="both patches and a grid"):
        model(ids, pixel_values=pixels)
    bad_ids = ids.repeat(2, 1)
    bad_ids[0, 5], bad_ids[1, -1] = 9, 97
    with pytest.raises(ValueError, match="cannot cross prompt rows"):
        model(bad_ids, **batched)

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("warm", text[0].tolist(), max_new_tokens=1)
    warm = [event for _ in range(text.size(1)) for event in engine.step()]
    assert len(warm) == 1 and warm[0][0] == "warm"
    assert len(engine._prefix) == 2
    processor_inputs = {
        "input_ids": ids, **media, "second_per_grid_ts": [1.0],
        "mm_token_type_ids": (ids == 97).long() + 2 * (ids == 98),
    }
    engine.submit("first", ids[0].tolist(), processor_inputs=processor_inputs, max_new_tokens=3)
    pixels.zero_()
    actual = {key: [] for key in expected}
    for key, token, _ in engine.step():
        actual[key].append(token)
    engine.submit("second", ids[0].tolist(), processor_inputs=other, max_new_tokens=3)
    engine.submit("text", text[0].tolist(), max_new_tokens=3)
    for key, token, _ in engine.step():
        actual[key].append(token)
    first, second = [engine._active[key].pages for key in ("first", "second")]
    assert set(map(id, first)).isdisjoint(map(id, second))
    for _ in range(6):
        for key, token, finished in engine.step():
            actual[key].append(token)
            assert finished == (len(actual[key]) == 3)
    assert actual == expected


@torch.inference_mode()
def test_onevision_calibration_uses_prepared_image_and_video_activations(tmp_path):
    source, reference, ids, media = _onevision_source(tmp_path, "cpu", publisher_names=True)
    text = [[3, 12, 5, 4, 7]]
    row = {
        "input_ids": ids, "attention_mask": torch.ones_like(ids), **media,
        "mm_token_type_ids": (ids == 97).long() + 2 * (ids == 98),
    }
    projection = reference.model.language_model.layers[0].self_attn.q
    observed = []
    with projection.register_forward_pre_hook(lambda module, args: observed.append(args[0].flatten(0, 1))):
        reference(torch.tensor(text), use_cache=False)
        reference(ids, use_cache=False)
        reference(ids, **media, use_cache=False)

    def group_order(media_activations):
        powers = torch.cat((observed[0], media_activations)).float().square().sum(0)
        order = torch.argsort(powers, descending=True, stable=True)
        groups = torch.empty_like(order, dtype=torch.int32)
        groups[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
        return groups

    expected = group_order(observed[2])
    assert not expected.equal(group_order(observed[1]))
    path = tmp_path / "calibrated"
    quantize_checkpoint(
        source, path, group_size=16, checkpoint_format="gptq_v2", calibration_data=iter((text, row)), desc_act=True,
    )
    weights = dict(checkpoint_tensors(path))
    assert weights["model.language_model.layers.0.self_attn.q.g_idx"].equal(expected)
    assert sum(name.endswith(".qweight") for name in weights) == 14
    for name, tensor in reference.state_dict().items():
        if name.startswith("model.visual."):
            torch.testing.assert_close(weights[name], tensor, rtol=0, atol=0)
    reference.load_state_dict(unpack_weights(weights, "gptq_v2", 16, torch.float32), strict=True)
    model = load_checkpoint(path, dtype=torch.float32)
    prefill, cached, tokens = _trace(model, ids, media)
    want, want_cached, want_tokens = _trace(reference, ids, media)
    torch.testing.assert_close(prefill.logits, want.logits, atol=4e-6, rtol=4e-5)
    torch.testing.assert_close(cached, want_cached, atol=4e-6, rtol=4e-5)
    assert tokens == want_tokens


@torch.inference_mode()
def test_invalid_onevision_calibration_rows_never_publish(tmp_path):
    source, _, ids, media = _onevision_source(tmp_path, "cpu")
    row = {"input_ids": ids, **media}
    for update, message in (
        ({"attention_mask": ids.ne(97)}, "must be unpadded"),
        ({"position_ids": torch.arange(ids.size(-1))[None]}, "Unsupported calibration processor inputs"),
        ({"image_grid_thw": None}, "both patches and a grid"),
        ({"input_ids": ids.masked_fill(ids == 98, 4)}, "must match placeholders"),
    ):
        target = tmp_path / "invalid"
        with pytest.raises(ValueError, match=message):
            quantize_checkpoint(
                source, target, group_size=16, checkpoint_format="gptq_v2", calibration_data=[row | update],
            )
        assert not target.exists()


@pytest.mark.parametrize("legacy", [True, False])
@torch.inference_mode()
def test_onevision_raw_media_processor_drives_pack_reload_and_dispatch(tmp_path, legacy):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    from gptqmodel.models.ports.llava_onevision1_5.processing import LlavaOnevision15Processor
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    from gptqmodel.models.ports.runtime import TokenizersBackend
    from gptqmodel_torch.onevision15_processor import OneVision15Processor

    source, reference_model, _, _ = _onevision_source(tmp_path, "cpu")
    image_marker, video_marker = "<|image_pad|>", "<|video_pad|>"
    vocab = {str(i): i for i in range(128) if i not in (0, 3, 4, 97, 98)}
    vocab.update({"[UNK]": 0, "compare": 3, "details": 4, image_marker: 97, video_marker: 98})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens([AddedToken(value, special=True) for value in (image_marker, video_marker)])
    backend.save(str(source / "tokenizer.json"))
    settings = {"patch_size": 2, "temporal_patch_size": 1, "merge_size": 2, "min_pixels": 64, "max_pixels": 256}
    video_settings = settings if legacy else {**settings, "max_pixels": 144}
    if legacy:
        sidecar = {**settings, "size": {"shortest_edge": 32, "longest_edge": 512}}
        (source / "preprocessor_config.json").write_text(json.dumps(sidecar))
    else:
        (source / "processor_config.json").write_text(json.dumps({
            "image_processor": settings, "video_processor": video_settings,
        }))
    reference = LlavaOnevision15Processor(
        image_processor=Qwen2VLImageProcessor(**settings),
        video_processor=Qwen2VLVideoProcessor(**video_settings, do_sample_frames=False, cap_pixels_per_frame=False),
        tokenizer=TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]"),
    )
    prompt = f"compare {image_marker} {video_marker} {image_marker} details"
    rng = torch.Generator().manual_seed(54)
    small, large = (torch.randint(256, (3, h, w), dtype=torch.uint8, generator=rng) for h, w in ((3, 7), (18, 19)))
    video = torch.stack((large, large.flip(-1), large.flip(-2)))
    expected = reference(text=prompt, images=[small, large], videos=[video], return_tensors="pt")
    process = OneVision15Processor.load(src=source)
    row = process(prompt, images=[small, large], videos=video)
    for key, value in row.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="one image per"):
        process(prompt, images=small, videos=video)
    with pytest.raises(ValueError, match="decoded uint8 RGB frames"):
        process(video_marker, videos=large)

    packed = tmp_path / "packed-processor"
    quantize_checkpoint(source, packed, calibration_data=[row], group_size=16, checkpoint_format="gptq_v2")
    reloaded = OneVision15Processor.load(src=packed)(prompt, images=[small, large], videos=video)
    for key, value in row.items():
        torch.testing.assert_close(value, reloaded[key], atol=0, rtol=0)
    model = load_checkpoint(packed, dtype=torch.float32)
    reference_model.load_state_dict(unpack_weights(dict(checkpoint_tensors(packed)), "gptq_v2", 16, torch.float32))
    ids = reloaded["input_ids"]
    media = {key: value for key, value in reloaded.items() if key != "input_ids"}
    prefill, cached, tokens = _trace(reference_model, ids, media)
    got, got_cached, _ = _trace(model, ids, media)
    torch.testing.assert_close(got.logits, prefill.logits, atol=4e-6, rtol=4e-5)
    torch.testing.assert_close(got_cached, cached, atol=4e-6, rtol=4e-5)
    engine = model.continuous_dispatch()
    engine.submit("media", ids[0].tolist(), max_new_tokens=3, processor_inputs=reloaded)
    assert [token for _ in range(3) for _, token, _ in engine.step()] == tokens
