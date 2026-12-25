# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor, prompt-template, and image-resize contracts for PaddleOCR-VL."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from gptqmodel.models.ports.paddleocr_vl.image_processing_paddleocr_vl import (
    PaddleOCRVLImageProcessor,
    smart_resize,
)
from gptqmodel.models.ports.paddleocr_vl.processing_paddleocr_vl import (
    PaddleOCRVLProcessor,
)
from gptqmodel.models.ports.runtime import PreTrainedTokenizerBase, TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "paddleocr_vl"

_SPECIAL_TOKENS = {
    "<|begin_of_sentence|>": 100273,
    "<|end_of_sentence|>": 100274,
    "<|IMAGE_START|>": 101305,
    "<|IMAGE_PLACEHOLDER|>": 100295,
    "<|IMAGE_END|>": 101306,
    "<|VIDEO_PLACEHOLDER|>": 101307,
}
_TOKEN_PIECES = (
    ("<|begin_of_sentence|>", [100273]),
    ("<|IMAGE_START|>", [101305]),
    ("<|IMAGE_PLACEHOLDER|>", [100295]),
    ("<|IMAGE_END|>", [101306]),
    ("Assistant", [92267]),
    ("User", [2969]),
    ("OCR", [93972, 2497]),
    (":", [93963]),
    (" ", [93919]),
    ("\n", [23]),
)
_DECODE_PIECES = {
    100273: "<|begin_of_sentence|>",
    100274: "<|end_of_sentence|>",
    101305: "<|IMAGE_START|>",
    100295: "<|IMAGE_PLACEHOLDER|>",
    101306: "<|IMAGE_END|>",
    101307: "<|VIDEO_PLACEHOLDER|>",
    92267: "Assistant",
    2969: "User",
    93963: ":",
    93919: " ",
    23: "\n",
}
_SPECIAL_IDS = {
    100273,
    100274,
    101305,
    100295,
    101306,
    101307,
}


class _FixtureTokenizer(PreTrainedTokenizerBase):
    """Deterministic tokenizer for the published prompt-ID contract."""

    def __init__(self):
        super().__init__(
            pad_token="<|end_of_sentence|>",
            bos_token="<|begin_of_sentence|>",
            eos_token="<|end_of_sentence|>",
            unk_token="<|unknown|>",
        )
        self.last_call_kwargs = {}

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return _SPECIAL_TOKENS.get(tokens, 0)
        return [_SPECIAL_TOKENS.get(token, 0) for token in tokens]

    def _encode(self, text: str) -> list[int]:
        ids = []
        index = 0
        while index < len(text):
            for piece, values in _TOKEN_PIECES:
                if text.startswith(piece, index):
                    ids.extend(values)
                    index += len(piece)
                    break
            else:
                ids.append(90000 + ord(text[index]))
                index += 1
        return ids

    def __call__(self, text, return_tensors=None, **kwargs):
        self.last_call_kwargs = dict(kwargs)
        texts = [text] if isinstance(text, str) else list(text)
        rows = [self._encode(sample) for sample in texts]
        if return_tensors == "pt":
            width = max((len(row) for row in rows), default=0)
            padded = [row + [0] * (width - len(row)) for row in rows]
            mask = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}

    def decode(self, tokens, skip_special_tokens=False, **kwargs):
        pieces = []
        values = [int(token) for token in tokens]
        index = 0
        while index < len(values):
            token = values[index]
            if token == 93972 and index + 1 < len(values) and values[index + 1] == 2497:
                pieces.append("OCR")
                index += 2
                continue
            if skip_special_tokens and token in _SPECIAL_IDS:
                index += 1
                continue
            if token in _DECODE_PIECES:
                pieces.append(_DECODE_PIECES[token])
            elif token >= 90000:
                pieces.append(chr(token - 90000))
            index += 1
        return "".join(pieces)

    def batch_decode(self, sequences, skip_special_tokens=False, **kwargs):
        return [
            self.decode(row, skip_special_tokens=skip_special_tokens, **kwargs)
            for row in sequences
        ]


@pytest.fixture(scope="module")
def inputs():
    return load_file(str(FIXTURES / "inputs.safetensors"))


@pytest.fixture(scope="module")
def outputs():
    return load_file(str(FIXTURES / "outputs.safetensors"))


def _rgb_image(inputs):
    return Image.fromarray(inputs["rgb"].numpy(), mode="RGB")


def test_smart_resize_rules_and_bounds():
    assert smart_resize(130, 249) == (252, 476)
    assert smart_resize(10, 20, min_pixels=100, max_pixels=100000) == (28, 56)
    assert smart_resize(40, 10, min_pixels=100, max_pixels=100000) == (112, 28)
    assert smart_resize(42, 42, min_pixels=100, max_pixels=100000) == (56, 56)
    assert smart_resize(42, 42) == (336, 336)
    assert smart_resize(1000, 1000, min_pixels=100, max_pixels=100000) == (308, 308)
    assert smart_resize(28, 28, min_pixels=100, max_pixels=100000) == (28, 28)
    with pytest.raises(ValueError, match="aspect ratio"):
        smart_resize(20, 5000)
    with pytest.raises(ValueError, match="positive"):
        smart_resize(0, 28)


def test_image_processor_fixture_and_batch_shape(inputs, outputs):
    processor = PaddleOCRVLImageProcessor(patch_size=14, merge_size=2)
    result = processor([_rgb_image(inputs)], return_tensors="pt")
    assert result["image_grid_thw"].tolist() == [[1, 18, 34]]
    torch.testing.assert_close(
        result["pixel_values"],
        outputs["pixel_values"],
        atol=3e-7,
        rtol=0.0,
    )

    small = Image.new("RGB", (28, 28), color=(255, 0, 0))
    batch = processor(
        [_rgb_image(inputs), small],
        return_tensors="pt",
        min_pixels=100,
        max_pixels=100000,
    )
    assert batch["pixel_values"].shape == (180 + 4, 3, 14, 14)
    assert batch["image_grid_thw"].tolist() == [[1, 10, 18], [1, 2, 2]]
    with pytest.raises(ValueError, match="empty"):
        processor([], return_tensors="pt")
    with pytest.raises(ValueError, match="Nested"):
        processor([[small]], return_tensors="pt")


def test_image_processor_save_roundtrip(tmp_path):
    processor = PaddleOCRVLImageProcessor(
        patch_size=14,
        merge_size=2,
        min_pixels=200000,
        max_pixels=900000,
        image_mean=(0.4, 0.5, 0.6),
        image_std=(0.2, 0.2, 0.2),
    )
    processor.save_pretrained(tmp_path)
    loaded = PaddleOCRVLImageProcessor.from_pretrained(tmp_path)
    assert loaded.to_dict() == processor.to_dict()


def test_prompt_fixture_ids_mask_and_pixel_outputs(inputs, outputs):
    processor = PaddleOCRVLProcessor(
        PaddleOCRVLImageProcessor(patch_size=14, merge_size=2),
        _FixtureTokenizer(),
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "OCR:"},
                {"type": "image", "image": _rgb_image(inputs)},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text == (
        "<|begin_of_sentence|>User: "
        "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>OCR:\nAssistant:\n"
    )
    result = processor(text=text, images=[_rgb_image(inputs)], return_tensors="pt")
    assert torch.equal(result["input_ids"], outputs["prompt.input_ids"])
    assert torch.equal(result["attention_mask"], outputs["prompt.attention_mask"])
    torch.testing.assert_close(result["pixel_values"], outputs["pixel_values"], atol=3e-7, rtol=0.0)
    assert result["image_grid_thw"].tolist() == [[1, 18, 34]]
    assert result["input_ids"].shape == (1, 166)

    combined = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True,
    )
    assert combined.keys() == result.keys()
    for key in result:
        torch.testing.assert_close(combined[key], result[key])


def test_template_rendering_and_no_automatic_special_tokens(inputs):
    tokenizer = _FixtureTokenizer()
    processor = PaddleOCRVLProcessor(PaddleOCRVLImageProcessor(), tokenizer)
    image = _rgb_image(inputs)
    messages = [
        {"role": "system", "content": "follow instructions"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "read this"},
                {"type": "image", "image": image},
                {"type": "image", "image": image},
            ],
        },
    ]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert rendered == (
        "<|begin_of_sentence|>follow instructions\nUser: "
        "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
        "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
        "read this\nAssistant:\n"
    )
    conversation = messages + [{"role": "assistant", "content": "answer"}]
    rendered = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    assert rendered.endswith("Assistant:\nanswer<|end_of_sentence|>Assistant:\n")

    ids = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    assert isinstance(ids, list)
    assert tokenizer.last_call_kwargs["add_special_tokens"] is False
    batch = processor.apply_chat_template([messages, messages], tokenize=True)
    assert len(batch) == 2 and batch[0] == batch[1]

    with pytest.raises(ValueError, match="video"):
        processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video", "video": "x"}]}],
            tokenize=False,
        )
    with pytest.raises(ValueError, match="Unsupported message role"):
        processor.apply_chat_template([{"role": "tool", "content": "x"}], tokenize=False)


def test_placeholder_expansion_batch_decode_and_errors(inputs):
    tokenizer = _FixtureTokenizer()
    processor = PaddleOCRVLProcessor(PaddleOCRVLImageProcessor(), tokenizer)
    image = _rgb_image(inputs)
    text = "<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>OCR:\nAssistant:\n"
    result = processor(text=text, images=[image], return_tensors="pt")
    ids = result["input_ids"][0].tolist()
    assert ids.count(100295) == 153
    assert tokenizer.last_call_kwargs["add_special_tokens"] is False

    with pytest.raises(ValueError, match="Found 2 images"):
        processor(text=text, images=[image, image], return_tensors="pt")
    with pytest.raises(ValueError, match="placeholder count exceeds"):
        processor(
            text=text + "<|IMAGE_PLACEHOLDER|>",
            images=[image],
            return_tensors="pt",
        )
    with pytest.raises(ValueError, match="Found 1 images"):
        processor(text="<|begin_of_sentence|>no image", images=[image], return_tensors="pt")
    with pytest.raises(ValueError, match="Images were supplied"):
        processor(images=[image], return_tensors="pt")

    decoded = processor.batch_decode(
        [[100273, 90000 + ord("A"), 100295], [90000 + ord("B")]],
        skip_special_tokens=True,
    )
    assert decoded == ["A", "B"]
    assert tokenizer.decode([100273, 90000 + ord("A")], skip_special_tokens=False) == (
        "<|begin_of_sentence|>A"
    )

    with pytest.raises(ValueError, match="video"):
        processor(text=text, images=[image], videos=[image], return_tensors="pt")


def test_processor_save_and_load(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=128)
    tokenizer = TokenizersBackend.from_pretrained(str(tmp_path))
    image_processor = PaddleOCRVLImageProcessor(patch_size=14, merge_size=2)
    processor = PaddleOCRVLProcessor(image_processor, tokenizer)
    processor.save_pretrained(tmp_path)
    loaded = PaddleOCRVLProcessor.from_pretrained(str(tmp_path))
    assert loaded.image_processor.to_dict() == image_processor.to_dict()
    sample = processor.tokenizer("hello world", return_tensors="pt")
    transferred = loaded.tokenizer("hello world", return_tensors="pt")
    assert torch.equal(sample["input_ids"], transferred["input_ids"])
    with pytest.raises(NotImplementedError):
        processor.save_pretrained(tmp_path, push_to_hub=True)


def test_saved_resample_and_call_override(tmp_path, inputs):
    image = _rgb_image(inputs)
    nearest = Image.Resampling.NEAREST
    PaddleOCRVLImageProcessor(resample=nearest).save_pretrained(tmp_path)
    loaded = PaddleOCRVLImageProcessor.from_pretrained(tmp_path)
    expected = PaddleOCRVLImageProcessor()(image, resample=nearest, return_tensors="pt")["pixel_values"]
    actual = loaded(image, return_tensors="pt")["pixel_values"]
    override = loaded(image, resample=Image.Resampling.BICUBIC, return_tensors="pt")["pixel_values"]
    assert not torch.equal(expected, override)
    assert torch.equal(actual, expected)


def test_chat_image_url_field(tmp_path, inputs):
    processor = PaddleOCRVLProcessor(PaddleOCRVLImageProcessor(), _FixtureTokenizer())
    image = _rgb_image(inputs)
    path = tmp_path / "sample.png"
    image.save(path)
    messages = [{"role": "user", "content": [{"type": "image", "url": path.as_uri()}]}]
    encoded = processor.apply_chat_template(messages, return_dict=True, return_tensors="pt")
    expected = processor.image_processor(image, return_tensors="pt")
    assert torch.equal(encoded["pixel_values"], expected["pixel_values"])


def test_chat_rejects_audio():
    processor = PaddleOCRVLProcessor(PaddleOCRVLImageProcessor(), _FixtureTokenizer())
    with pytest.raises(ValueError, match="audio"):
        processor.apply_chat_template([{"role": "user", "content": [{"type": "audio", "audio": "x"}]}])
