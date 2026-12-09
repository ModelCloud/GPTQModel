# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise OneVision's released layout and isolated media KV paths."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.ports.llava_onevision1_5.configuration import LlavaOnevision15Config
from gptqmodel.models.ports.llava_onevision1_5.modeling import LlavaOnevision15ForConditionalGeneration
from gptqmodel_torch import load_checkpoint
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


@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_packed_onevision_images_video_cache_and_dispatch(tmp_path, device, kind):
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
    if kind == "gemm":
        tensors = {_publisher_name(name): value for name, value in tensors.items()}
    save_file(tensors, source / "model.safetensors")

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
    ids = torch.tensor([[1, 5, 6, 7, 97, 97, 98, 98, 98, 98, 9]], device=device)
    image_grid = torch.tensor([[1, 2, 4]], device=device)
    video_grid = torch.tensor([[2, 4, 2]], device=device)
    media = {
        "pixel_values": pixels, "image_grid_thw": image_grid,
        "pixel_values_videos": frames, "video_grid_thw": video_grid,
    }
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

    engine = model.continuous_dispatch(page_size=2, max_batch_size=3)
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
