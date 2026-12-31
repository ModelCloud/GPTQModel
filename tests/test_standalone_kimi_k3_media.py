# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_kimi_k3 import _converted_reference, _tiny_source


_MARKER = 31
_PAD = 0


def _media_requests(device):
    pixels = torch.sin(torch.arange(24 * 3 * 2 * 2, dtype=torch.float32, device=device)).reshape(24, 3, 2, 2)
    ids = torch.tensor([[1, 3, _MARKER, 4, 5, 6]], device=device)
    grids = torch.tensor([[1, 2, 4], [2, 2, 4]], device=device)
    image = {"pixel_values": pixels[:8], "grid_thws": grids[:1]}
    video = {"pixel_values": pixels[8:], "grid_thws": grids[1:]}
    return [(ids, image), (ids, video), (torch.tensor([[1, 3, 2, 4, 5]], device=device), {})]


def _trace(model, device, standalone):
    output = {}
    for index, (ids, media) in enumerate(_media_requests(device)):
        mask = torch.ones_like(ids)
        result = model(ids, attention_mask=mask, **media, use_cache=True)
        cache = result.cache
        output[f"{index}.prefill"] = result.logits.cpu()
        expanded_length = ids.size(1) + bool(media)
        assert result.logits.size(1) == expanded_length
        tokens = []
        for step in range(3):
            token = result.logits[:, -1:].argmax(-1)
            tokens.append(token.item())
            suffix = ids.new_ones(1, 1 + step)
            prompt = mask if step != 1 else ids.new_ones(1, expanded_length)
            result = model(token, attention_mask=torch.cat((prompt, suffix), -1), use_cache=True, cache=cache)
            output[f"{index}.step.{step}"] = result.logits.cpu()
        output[f"{index}.tokens"] = torch.tensor(tokens)

    # The video has only one merged spatial feature while the image has two.
    # A shorter row needs one additional pad on the left after marker expansion.
    ids = torch.tensor([[1, _MARKER, 4, 5], [_PAD, 2, _MARKER, 6]], device=device)
    requests = _media_requests(device)
    media = {key: torch.cat((requests[0][1][key], requests[1][1][key])) for key in requests[0][1]}
    media["grid_thws"][1] = ids.new_tensor([2, 2, 2])
    media["pixel_values"] = media["pixel_values"][:16]
    result = model(ids, attention_mask=ids.ne(_PAD).long(), **media, use_cache=True)
    cache = result.cache
    mask = cache.media_attention_mask if standalone else cache.multimodal_attention_mask
    assert mask.tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
    output["left_padded"] = result.logits[mask.bool()].cpu()
    next_token = result.logits[:, -1:].argmax(-1)
    output["left_padded_cached"] = model(next_token, cache=cache, use_cache=True).logits.cpu()
    return output


@torch.inference_mode()
def _worker(source, target, mode, device):
    from datashoal import SafeTensors

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    if mode != "native":
        quantize_checkpoint(source, target, group_size=16, checkpoint_format=mode)
    else:
        target.mkdir()
    model = load_checkpoint(source if mode == "native" else target, dtype=torch.float32, device=device)
    traces = _trace(model, device, standalone=True)
    assert not torch.equal(traces["0.prefill"], traces["1.prefill"])

    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    for index, (ids, media) in enumerate(_media_requests(device)):
        dispatcher.submit(index, ids[0].tolist(), max_new_tokens=3, processor_inputs=media or None)
    emitted = [[], [], []]
    for _ in range(16):
        for key, token, done in dispatcher.step():
            emitted[key].append(token)
            assert done == (len(emitted[key]) == 3)
    for index, tokens in enumerate(emitted):
        assert tokens == traces[f"{index}.tokens"].tolist()
    ids, media = _media_requests(device)[0]
    dispatcher.submit("plain", ids[0].tolist(), max_new_tokens=1)
    for _ in ids[0]:
        event = dispatcher.step()
        if event:
            assert event[0][0] == "plain" and event[0][2]
            break
    else:
        raise AssertionError("The plain prefix did not finish")
    dispatcher.submit("private", ids[0].tolist(), max_new_tokens=1, processor_inputs=media)
    dispatcher.submit("shared", ids[0].tolist(), max_new_tokens=1)
    dispatcher._admit()
    assert dispatcher._active["private"].position == 0
    assert dispatcher._active["shared"].position == 4
    assert {key: token for key, token, _ in dispatcher.step()}["private"] == emitted[0][0]
    with pytest.raises(ValueError, match="number of prompt placeholders"):
        model(ids.masked_fill(ids == _MARKER, 3), **media)
    with pytest.raises(ValueError, match="complete spatial merge blocks"):
        model(ids, pixel_values=media["pixel_values"], grid_thws=ids.new_tensor([[1, 1, 8]]))
    SafeTensors.save(target / "media_trace.safetensors", traces)


def _tiny_media_source():
    from gptqmodel.models.ports.kimi_k3.configuration_kimi_k3 import KimiK3Config, KimiK3VisionConfig
    from gptqmodel.models.ports.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration

    text_model, config, source, reference = _tiny_source()
    vision = KimiK3VisionConfig(
        patch_size=2, init_pos_emb_height=2, init_pos_emb_width=2, init_pos_emb_time=4,
        vt_num_attention_heads=2, vt_num_hidden_layers=2, vt_hidden_size=8, qkv_hidden_size=16,
        vt_intermediate_size=16, text_hidden_size=32, _attn_implementation="eager",
    )
    config.update(vision_config=vision.to_dict(), media_placeholder_token_id=_MARKER, pad_token_id=_PAD)
    combined = KimiK3Config(text_model.config, vision, media_placeholder_token_id=_MARKER, pad_token_id=_PAD)
    model = KimiK3ForConditionalGeneration(combined).eval()
    source.update({name: value for name, value in model.state_dict().items() if not name.startswith("language_model.")})
    return model, config, source, reference


@pytest.mark.parametrize("mode", ["native", "gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_kimi_k3_moonvit_v2_prepared_media(tmp_path, mode, device):
    from datashoal import SafeTensors

    torch.manual_seed(418)
    model, config, source, reference = _tiny_media_source()
    source_dir, packed_dir = tmp_path / "source", tmp_path / "packed"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source_dir / "model.safetensors", source, metadata={"format": "pt"})
    subprocess.run([sys.executable, "-m", __name__, str(source_dir), str(packed_dir), mode, device], check=True, timeout=120)

    if mode != "native":
        reference = _converted_reference(packed_dir, mode, reference)
    model.language_model.load_state_dict(reference, strict=True)
    expected = _trace(model.to(device), device, standalone=False)
    with SafeTensors.load(packed_dir / "media_trace.safetensors") as trace:
        for name, value in expected.items():
            torch.testing.assert_close(trace.torch(name), value, atol=2e-6, rtol=2e-4, msg=lambda error: f"{name}\n{error}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
