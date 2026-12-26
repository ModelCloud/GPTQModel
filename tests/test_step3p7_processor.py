# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.7-Flash image preprocessing and prompt expansion tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.step3p7.configuration_step3p7 import Step3p7Config
from gptqmodel.models.ports.step3p7.image_processing_step3p7 import (
    Step3p7ImageProcessor,
    plan_image_resize,
)
from gptqmodel.models.ports.step3p7.processing_step3p7 import Step3p7Processor


FIXTURES = Path(__file__).parent / "fixtures/cleanroom/step3p7"
PROCESSOR = load_file(str(FIXTURES / "processor.safetensors"))


def _rgb_image() -> Image.Image:
    rgb = PROCESSOR["rgb"].permute(1, 2, 0).numpy()
    return Image.fromarray(rgb, mode="RGB")


def _write_tokenizer(path: Path) -> None:
    vocab = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<im_start>": 3,
        "<im_end>": 4,
        "<patch_start>": 5,
        "<patch_end>": 6,
        "<patch_newline>": 7,
        **{f"w{i}": i + 5 for i in range(3, 57)},
        "<im_patch>": 63,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<pad>",
        additional_special_tokens=[
            "<im_start>",
            "<im_end>",
            "<patch_start>",
            "<patch_end>",
            "<patch_newline>",
            "<im_patch>",
        ],
    ).save_pretrained(path)


def test_image_processor_matches_frozen_fixture_exactly():
    processor = Step3p7ImageProcessor()
    out = processor(_rgb_image(), return_tensors="pt")
    expected = PROCESSOR
    assert out["pixel_values"].shape == (1, 3, 728, 728)
    assert out["pixel_values_local"].shape == (3, 3, 504, 504)
    assert torch.equal(out["num_local_patches"], expected["num_local_patches"])
    assert out["num_local_patches"].dtype == torch.int64
    assert out["patch_newline_masks"].dtype == torch.bool
    assert torch.equal(out["patch_newline_masks"], expected["patch_newline_masks"])
    assert torch.isfinite(out["pixel_values"]).all()
    assert torch.isfinite(out["pixel_values_local"]).all()
    torch.testing.assert_close(out["pixel_values"], expected["pixel_values"], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        out["pixel_values_local"], expected["pixel_values_local"], atol=1e-6, rtol=0
    )


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (
            150,
            64,
            {
                "padded_width": 150,
                "padded_height": 64,
                "width": 150,
                "height": 64,
                "window": 64,
                "columns": 3,
                "rows": 1,
                "snapped_width": 192,
                "snapped_height": 64,
            },
        ),
        (
            100,
            10,
            {
                "padded_width": 100,
                "padded_height": 100,
                "width": 100,
                "height": 100,
                "window": None,
                "columns": 0,
                "rows": 0,
                "snapped_width": 100,
                "snapped_height": 100,
            },
        ),
        (
            200,
            100,
            {
                "padded_width": 200,
                "padded_height": 100,
                "width": 200,
                "height": 100,
                "window": 100,
                "columns": 2,
                "rows": 1,
                "snapped_width": 200,
                "snapped_height": 100,
            },
        ),
        (
            140,
            100,
            {
                "padded_width": 140,
                "padded_height": 100,
                "width": 140,
                "height": 100,
                "window": None,
                "columns": 0,
                "rows": 0,
                "snapped_width": 140,
                "snapped_height": 100,
            },
        ),
        (
            1500,
            800,
            {
                "padded_width": 1500,
                "padded_height": 800,
                "width": 1500,
                "height": 800,
                "window": 504,
                "columns": 3,
                "rows": 2,
                "snapped_width": 1512,
                "snapped_height": 1008,
            },
        ),
        (
            100,
            2000,
            {
                "padded_width": 100,
                "padded_height": 2000,
                "width": 100,
                "height": 2000,
                "window": 100,
                "columns": 1,
                "rows": 20,
                "snapped_width": 100,
                "snapped_height": 2000,
            },
        ),
        (
            100,
            4000,
            {
                "padded_width": 100,
                "padded_height": 4000,
                "width": 75,
                "height": 3024,
                "window": 75,
                "columns": 1,
                "rows": 41,
                "snapped_width": 75,
                "snapped_height": 3075,
            },
        ),
    ],
)
def test_image_plan_padding_capping_snapping_and_local_rules(width, height, expected):
    plan = plan_image_resize(width, height)
    for key, value in expected.items():
        assert plan[key] == value, (key, plan[key], value)


def test_image_processor_no_local_views_and_empty_local_tensor():
    image = Image.new("RGB", (140, 100), color=(255, 0, 0))
    out = Step3p7ImageProcessor()(image, return_tensors="pt")
    assert out["pixel_values"].shape == (1, 3, 728, 728)
    assert out["pixel_values_local"].shape == (0, 3, 504, 504)
    assert out["num_local_patches"].tolist() == [0]
    assert out["patch_newline_masks"].shape == (1, 0)


def test_image_processor_pads_small_extreme_aspect_bottom_right_black():
    image = Image.new("RGB", (10, 100), color=(255, 255, 255))
    out = Step3p7ImageProcessor()(image, return_tensors="pt")
    assert out["num_local_patches"].tolist() == [0]
    values = out["pixel_values"][0]
    top = values[:, :10, :10]
    bottom = values[:, 720:, 720:]
    assert top.mean().item() > bottom.mean().item()
    assert torch.isfinite(values).all()


def test_processor_expands_local_groups_then_global_and_preserves_ids(tmp_path):
    _write_tokenizer(tmp_path)
    tokenizer = TokenizersBackend.from_pretrained(str(tmp_path))
    config = Step3p7Config.from_pretrained(FIXTURES)
    processor = Step3p7Processor(Step3p7ImageProcessor(), tokenizer, config=config)
    out = processor(
        text="w3 <im_patch> w4",
        images=_rgb_image(),
        return_tensors="pt",
        add_special_tokens=False,
    )
    assert out["pixel_values"].shape == (1, 3, 728, 728)
    assert out["pixel_values_local"].shape == (3, 3, 504, 504)
    assert out["num_local_patches"].tolist() == [3]
    ids = out["input_ids"][0].tolist()
    expected = [
        8,  # w3
        5, 63, 6,  # local crop 1
        5, 63, 6,  # local crop 2
        5, 63, 6,  # local crop 3
        3, 63, 63, 63, 63, 4,  # global view
        9,  # w4
    ]
    assert ids == expected
    assert out["patch_newline_masks"].shape == (1, 3)
    assert not out["patch_newline_masks"].any()


def test_processor_release_grid_inserts_newlines_and_multi_image_order(tmp_path):
    _write_tokenizer(tmp_path)
    tokenizer = TokenizersBackend.from_pretrained(str(tmp_path))
    config = Step3p7Config.from_pretrained(FIXTURES)
    config.patch_token_len = 81
    config.image_token_len = 169
    processor = Step3p7Processor(Step3p7ImageProcessor(), tokenizer, config=config)
    small = Image.new("RGB", (28, 28), color=(20, 40, 60))
    wide = _rgb_image()
    out = processor(
        text="w3 <im_patch> w4 <im_patch> w5",
        images=[small, wide],
        return_tensors="pt",
        add_special_tokens=False,
    )
    assert out["pixel_values"].shape == (2, 3, 728, 728)
    assert out["pixel_values_local"].shape[0] == 3
    assert out["num_local_patches"].tolist() == [0, 3]
    assert out["patch_newline_masks"].tolist() == [[False, False, False], [True, True, True]]
    ids = out["input_ids"][0].tolist()
    assert ids.count(63) == 169 + 3 * 81 + 169
    assert ids.count(7) == 3 * 8
    assert ids[:5] == [8, 3, 63, 63, 63]
    second = ids.index(9)
    assert ids[second + 1 : second + 3] == [5, 63]
    assert ids[-2:] == [4, 10]


def test_processor_rejects_placeholder_count_mismatch(tmp_path):
    _write_tokenizer(tmp_path)
    tokenizer = TokenizersBackend.from_pretrained(str(tmp_path))
    config = Step3p7Config.from_pretrained(FIXTURES)
    processor = Step3p7Processor(Step3p7ImageProcessor(), tokenizer, config=config)
    with pytest.raises(ValueError, match="placeholder|image"):
        processor(text="no marker", images=_rgb_image(), return_tensors="pt")
    with pytest.raises(ValueError, match="placeholder|image"):
        processor(text="<im_patch> <im_patch>", images=_rgb_image(), return_tensors="pt")


def test_processor_from_pretrained_save_chat_template_and_hostile_auto_map(tmp_path):
    import json
    import shutil

    source = tmp_path / "source"
    source.mkdir()
    shutil.copy(FIXTURES / "config.json", source / "config.json")
    _write_tokenizer(source)
    template = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
    (source / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Step3p7Processor",
                "patch_token_len": 81,
                "image_token_len": 169,
                "chat_template": template,
                "auto_map": {"AutoProcessor": "evil_processor.EvilProcessor"},
            }
        )
    )
    payload = json.loads((source / "config.json").read_text())
    payload["auto_map"] = {"AutoConfig": "evil_config.EvilConfig"}
    (source / "config.json").write_text(json.dumps(payload))
    (source / "evil_processor.py").write_text(
        "raise AssertionError('checkpoint Python executed')\n"
    )
    (source / "evil_config.py").write_text(
        "raise AssertionError('checkpoint Python executed')\n"
    )

    processor = Step3p7Processor.from_pretrained(
        str(source), trust_remote_code=True
    )
    assert processor.patch_token_len == 81
    assert processor.image_token_len == 169
    assert processor.chat_template == template
    assert processor.image_processor.patch_token_len == 81
    rendered = processor.apply_chat_template(
        [{"role": "user", "content": "w3"}], tokenize=False
    )
    assert rendered == "user:w3"

    destination = tmp_path / "saved"
    processor.save_pretrained(destination)
    reloaded = Step3p7Processor.from_pretrained(str(destination))
    assert reloaded.patch_token_len == 81
    assert reloaded.image_token_len == 169
    assert reloaded.chat_template == template
    out = reloaded(
        text="<im_patch>",
        images=_rgb_image(),
        return_tensors="pt",
        add_special_tokens=False,
    )
    assert out["input_ids"].shape[0] == 1
