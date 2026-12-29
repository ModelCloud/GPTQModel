# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from unittest.mock import Mock

import pytest
import torch

from gptqmodel.models.definitions.donut import DonutQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.ports.donut.configuration import DonutConfig
from gptqmodel.models.ports.donut.modeling import DonutForConditionalGeneration
from gptqmodel.models.ports.donut.processing import DonutImageProcessor, DonutProcessor
from gptqmodel.models.ports.native.auto import NativeProcessor
from gptqmodel.models.ports.nougat.processing import NougatImageProcessor, NougatProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.mark.parametrize(("layers", "positions", "count", "digest"), [
    (4, 3584, 484, "2b2dbb16a0cd1e10591dcf761d596e29e9bdbf2607cb65c3ab082746ecc76df5"),
    (10, 4096, 640, "2f9b33b845664b892707a6f260a094cbe885eddc8ce541bf51ff331b36522578"),
])
def test_released_nougat_checkpoint_layout(layers, positions, count, digest):
    config_dict = {
        "model_type": "vision-encoder-decoder",
        "encoder": {"model_type": "donut-swin", "image_size": [896, 672], "window_size": 7},
        "decoder": {
            "model_type": "mbart", "vocab_size": 50000, "max_position_embeddings": positions,
            "num_hidden_layers": 12, "decoder_layers": layers, "tie_word_embeddings": False,
        },
    }
    assert local_model_loader_for_config(config_dict) is DonutQModel.loader
    with torch.device("meta"):
        model = DonutForConditionalGeneration(DonutConfig.from_dict(config_dict))
    assert model.lm_head.weight is not model.decoder.token_embedding.weight
    tensors = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(tensors) == count
    assert hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


def _page():
    background = torch.full((3, 125, 62), 244, dtype=torch.uint8)
    ink = torch.arange(3 * 107 * 21).reshape(3, 107, 21).remainder(183).to(torch.uint8)
    background[:, 8:115, 19:40] = ink
    return background


@pytest.mark.parametrize(("crop", "align"), [(True, False), (True, True), (False, False)])
def test_page_geometry_matches_torchvision_reference(crop, align):
    transformers = pytest.importorskip("transformers")
    page = _page()
    options = {"size": {"height": 73, "width": 49}, "do_crop_margin": crop, "do_align_long_axis": align}
    images = [page, page.transpose(-1, -2), torch.full_like(page, 233)]
    actual = NougatImageProcessor(**options)(images).pixel_values
    reference = transformers.NougatImageProcessor(**dict(options, do_align_long_axis=False))
    # Apply the reference's single-image rotation before its batched path.
    if align:
        images[1] = images[1].rot90(-1, (-2, -1))
    expected = reference(images, return_tensors="pt").pixel_values
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("declared", ["image_processor_type", "processor_class"])
def test_offline_processor_metadata_round_trip(tmp_path, declared):
    source = tmp_path / "in"
    write_tiny_tokenizer(source, vocab_size=64, texts=["A scientific page."])
    config = DonutConfig()
    config.save(source)
    nougat_type = {"image_processor_type": "NougatImageProcessor", "processor_class": "NougatProcessor"}
    meta = {declared: nougat_type[declared], "size": {"height": 59, "width": 41}}
    (source / "preprocessor_config.json").write_text(json.dumps(meta))

    processor = NativeProcessor.load(source, local_files_only=True)
    assert type(processor) is NougatProcessor
    assert type(processor.image_processor) is NougatImageProcessor
    page = _page()
    text = "A scientific page."
    expected_ids = processor.tokenizer(text, return_tensors="pt").input_ids
    inputs = processor(images=page, text=text)
    assert set(inputs.keys()) == {"pixel_values", "labels"}
    torch.testing.assert_close(inputs.labels, expected_ids, atol=0, rtol=0)

    destination = tmp_path / "out"
    config.save(destination)
    processor.save(destination)
    reloaded = NativeProcessor.load(destination, local_files_only=True)
    assert type(reloaded) is NougatProcessor
    assert type(reloaded.image_processor) is NougatImageProcessor
    torch.testing.assert_close(reloaded(images=page).pixel_values, inputs.pixel_values, atol=0, rtol=0)
    torch.testing.assert_close(reloaded(text=text).input_ids, expected_ids, atol=0, rtol=0)

    meta.update(image_processor_type="DonutImageProcessor", processor_class="DonutProcessor")
    (source / "preprocessor_config.json").write_text(json.dumps(meta))
    restored_donut = NativeProcessor.load(source, local_files_only=True)
    assert type(restored_donut) is DonutProcessor
    assert type(restored_donut.image_processor) is DonutImageProcessor


def test_nougat_markdown_delegates_to_tokenicer():
    tokenizer = Mock(spec=TokenizersBackend)
    tokenizer.post_process_generation = Mock(return_value=["# Article"])
    processor = NougatProcessor(NougatImageProcessor(), tokenizer)
    assert processor.post_process_generation(["Article"], fix_markdown=True) == ["# Article"]
    tokenizer.post_process_generation.assert_called_once_with(["Article"], fix_markdown=True)
