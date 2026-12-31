# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Match released Qwen video processors and run their prepared dispatch inputs in isolation."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from safetensors.torch import load_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies


_PROMPT = "read <|vision_start|><|video_pad|><|vision_end|> here"
_FAMILIES = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "sensenova_loop")


def _frames(shape):
    return (torch.arange(math.prod(shape)).reshape(shape) * 37 + 11).to(torch.uint8)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = {"image_token": "<|image_pad|>", "video_token": "<|video_pad|>", "vision_start_token": "<|vision_start|>",
                   "vision_end_token": "<|vision_end|>"}
    vocab = {word: i for i, word in enumerate(("<pad>", "<unk>", "read", "here", "<", ">", ".", "seconds",
                                               *special.values(), *(str(i) for i in range(10))))}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
                                   extra_special_tokens=special)


def _oracle(family, tokenizer, **metadata):
    from transformers import (
        Qwen2_5_VLProcessor,
        Qwen2VLImageProcessor,
        Qwen2VLProcessor,
        Qwen2VLVideoProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    cls, video_cls = {
        "qwen2_vl": (Qwen2VLProcessor, Qwen2VLVideoProcessor),
        "qwen2_5_vl": (Qwen2_5_VLProcessor, Qwen2VLVideoProcessor),
    }.get(family, (Qwen3VLProcessor, Qwen3VLVideoProcessor))
    return cls(tokenizer=tokenizer, image_processor=Qwen2VLImageProcessor(), video_processor=video_cls(**metadata))


def _expect(reference, text, clips, rates, options):
    metadata = [{"total_num_frames": len(clip), "fps": rate, "frames_indices": list(range(len(clip)))}
                for clip, rate in zip(clips, rates, strict=True)]
    opts = {"fps": None, **options} if "num_frames" in options else options
    return reference(text=text, videos=clips, video_metadata=metadata, input_data_format="channels_first",
                     return_tensors="pt", **opts)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("sample", ({}, {"num_frames": 5, "do_sample_frames": True},
                                    {"do_sample_frames": False, "cap_pixels_per_frame": True, "max_video_tokens": 12}))
def test_video_processor_matches_pinned_layout_and_ids(family, sample):
    from gptqmodel_torch.qwen_video import QwenVLVideoProcessor

    timestamped = family not in {"qwen2_vl", "qwen2_5_vl"}
    # These are the video settings at Qwen2-VL-2B-Instruct@1860c46f, Qwen2.5-VL-7B-Instruct@cc594898,
    # Qwen3-VL-8B-Instruct@0c351dd0, Qwen3.5-9B@c2022362, and SenseNova-Loop-9B@ca05fa02.
    metadata = ({"size": {"shortest_edge": 4096, "longest_edge": 25165824}, "patch_size": 16,
                     "image_mean": [0.5] * 3, "image_std": [0.5] * 3} if timestamped else
                {"min_pixels": 3136, "max_pixels": 12845056, "patch_size": 14})
    tokenizer = _tokenizer()
    reference = _oracle(family, tokenizer, **metadata)
    processor = QwenVLVideoProcessor(tokenizer, {"model_type": family, "video_token_id": tokenizer.video_token_id,
                                                "vision_config": {"patch_size": metadata["patch_size"]}}, metadata)
    clips = [_frames((9, 3, 59, 97)), _frames((11, 3, 103, 73)).flip(0)]
    rates = [5, 9.5]
    prompt = _PROMPT + " " + _PROMPT
    expected = _expect(reference, prompt, clips, rates, sample)
    actual = processor(prompt, videos=clips, source_fps=rates, **sample)
    assert ("second_per_grid_ts" in actual) == ("second_per_grid_ts" in expected) == (family == "qwen2_5_vl")
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    if timestamped:
        assert actual["video_grid_thw"][0, 0] == (2 if not sample else 3 if sample.get("num_frames") else 5)
    else:
        assert actual["video_grid_thw"][0, 0] == (2 if sample.get("num_frames") else 5)
    assert actual["mm_token_type_ids"].eq(2).sum() == actual["video_grid_thw"].prod(-1).sum() // 4


def test_timestamped_video_preserves_duplicates_when_sampling_past_clip_length():
    from gptqmodel_torch.qwen_video import QwenVLVideoProcessor

    tokenizer = _tokenizer()
    model = {"model_type": "qwen3_vl", "video_token_id": tokenizer.video_token_id, "vision_config": {}}
    metadata = {"size": {"shortest_edge": 4096, "longest_edge": 25165824}}
    processor = QwenVLVideoProcessor(tokenizer, model, metadata)
    reference = _oracle(model["model_type"], tokenizer, **metadata)
    clip = _frames((3, 3, 31, 60))
    expected = _expect(reference, _PROMPT, [clip], [3], {"num_frames": 7})
    actual = processor(_PROMPT, videos=clip, source_fps=3, num_frames=7)
    assert actual["video_grid_thw"][0, 0] == 4
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_timestamped_resize_uses_padded_clip_area_before_rounding():
    from gptqmodel_torch.qwen_video import QwenVLVideoProcessor

    tokenizer = _tokenizer()
    model = {"model_type": "qwen3_vl", "video_token_id": tokenizer.video_token_id, "vision_config": {}}
    metadata = {"size": {"shortest_edge": 4096, "longest_edge": 27200}, "do_sample_frames": False}
    processor = QwenVLVideoProcessor(tokenizer, model, metadata)
    reference = _oracle(model["model_type"], tokenizer, **metadata)
    clip = _frames((5, 3, 192, 34))
    expected = _expect(reference, _PROMPT, [clip], [5], {})
    actual = processor(_PROMPT, videos=clip, source_fps=5)
    # Six padded frames make sqrt((6 * 192 * 34) / 27200) exactly 1.2.
    # First dividing the budget by six crosses the 160-pixel floor boundary.
    assert expected["video_grid_thw"].tolist() == [[3, 10, 2]]
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("family", _FAMILIES)
def test_video_raw_frames_reach_packed_dispatch(tmp_path, family):
    from tests.test_standalone_qwen2_vl import _source

    source = tmp_path / "source"
    _source(tmp_path, "qwen3_5" if family == "sensenova_loop" else family)
    if family == "sensenova_loop":
        path = source / "config.json"
        config = json.loads(path.read_text())
        config.update(model_type=family, architectures=["SenseNovaLoopForConditionalGeneration"],
                      loop_settings={"start": 0, "end": 2, "eval_count": 2, "counts": [2]})
        vision = config["vision_config"]
        vision["model_type"] = "qwen3_5_vision"
        path.write_text(json.dumps(config))
    frame = _frames((7, 3, 11, 15))
    other = _frames((9, 3, 15, 9)).flip(0)
    SafeTensors.save(tmp_path / "raw.safetensors", {"first": frame, "second": other})
    from transformers import PreTrainedTokenizerFast

    # The tiny fixture contains a WordLevel tokenizer. Use its serialized backend directly.
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(source / "tokenizer.json"), pad_token="<pad>", unk_token="<unk>")
    reference = _oracle(family, tokenizer, patch_size=2, temporal_patch_size=2, merge_size=2,
                        size={"shortest_edge": 16, "longest_edge": 256})
    expected = {}
    for key, clip, fps in (("first", frame, 4), ("second", other, 5)):
        inputs = _expect(reference, _PROMPT, [clip], [fps], {})
        expected.update({f"{key}.{name}": value for name, value in inputs.items() if isinstance(value, torch.Tensor)})
    SafeTensors.save(tmp_path / "reference.safetensors", expected)
    subprocess.run([sys.executable, "-m", "tests.test_standalone_qwen_video", str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=180)


@torch.inference_mode()
def _worker(root):
    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from gptqmodel_torch.qwen_video import QwenVLVideoProcessor

    source = root / "source"
    packed = quantize_checkpoint(source, root / "packed", group_size=16)
    processor = QwenVLVideoProcessor.load(src=packed)
    model = load_checkpoint(packed, dtype=torch.float32)
    raw = load_file(root / "raw.safetensors")
    reference = load_file(root / "reference.safetensors")
    requests = []
    for key, fps in (("first", 4), ("second", 5)):
        inputs = processor(_PROMPT, videos=raw[key], source_fps=fps)
        for label, value in inputs.items():
            torch.testing.assert_close(value, reference[f"{key}.{label}"], rtol=0, atol=0)
        requests.append(inputs)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    actual = {0: [], 1: []}
    for index, inputs in enumerate(requests):
        dispatcher.submit(index, inputs["input_ids"][0].tolist(), max_new_tokens=3, processor_inputs=inputs)
        for request, token, _ in dispatcher.step():
            actual[request].append(token)
    for _ in range(4):
        for request, token, _ in dispatcher.step():
            actual[request].append(token)
    for index, values in enumerate(requests):
        prefix = model(**values, use_cache=True)
        next_id = prefix.logits[:, -1:].argmax(-1)
        predicted = [next_id.item()]
        cache = prefix.cache
        for _ in range(2):
            result = model(next_id, cache=cache, use_cache=True)
            cache = result.cache
            next_id = result.logits[:, -1:].argmax(-1)
            predicted.append(next_id.item())
        assert actual[index] == predicted


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
