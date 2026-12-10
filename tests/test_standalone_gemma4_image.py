# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from PIL import Image


_PROMPT = "a<|image|> b<|image|> c"
_MARKERS = ("<|image>", "<|image|>", "<image|>")


def _fixture(directory, *, decision):
    from tokenizers import Tokenizer, models, pre_tokenizers

    base = ["<unk>", "a", "b", "c", "Ġ"]
    tokens = Tokenizer(models.BPE(vocab={token: i for i, token in enumerate(base)}, merges=[], unk_token="<unk>"))
    tokens.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokens.add_special_tokens(list(_MARKERS))
    tokens.save(str(directory / "tokenizer.json"))
    names = ("boi_token", "image_token", "eoi_token")
    ids = {f"{key}_id": tokens.token_to_id(token) for key, token in zip(names, _MARKERS, strict=True)}
    vision = {"patch_size": 2, "pooling_kernel_size": 3}
    model = {"model_type": "gemma4", "vision_config": vision, **ids}
    image = {"image_processor_type": "Gemma4ImageProcessor", "max_soft_tokens": 70, **vision}
    config = {"model_type": "jev", "text_config": model} if decision else model
    for filename, content in (
        ("config.json", config),
        ("processor_config.json", {"image_processor": image}),
        ("tokenizer_config.json", dict(zip(names, _MARKERS, strict=True))),
    ):
        (directory / filename).write_text(json.dumps(content), encoding="utf-8")
    return tokens, image


@pytest.mark.parametrize("decision,budget", [(False, 140), (True, 70)])
def test_gemma4_raw_image_processor_matches_reference(tmp_path, decision, budget):
    from transformers import Gemma4ImageProcessor as Reference

    from gptqmodel_torch.gemma4_image import Gemma4ImageProcessor

    tokens, processor_config = _fixture(tmp_path, decision=decision)
    images = [
        torch.randint(256, (3, 5, 1091), dtype=torch.uint8, generator=torch.Generator().manual_seed(10)),
        Image.new("RGBA", (12, 23), (21, 51, 103, 181)),
    ]
    processor = Gemma4ImageProcessor.from_checkpoint(tmp_path)
    result = processor(_PROMPT, images=images, max_soft_tokens=budget, add_special_tokens=False)
    reference = Reference(**processor_config)(images, max_soft_tokens=budget, return_tensors="pt")
    for key in ("pixel_values", "image_position_ids"):
        torch.testing.assert_close(result[key], reference[key], rtol=0, atol=0)
    first, second = reference["num_soft_tokens_per_image"]
    start, marker, end = _MARKERS
    expanded = f"a{start}{marker * first}{end} b{start}{marker * second}{end} c"
    ids = tokens.encode(expanded, add_special_tokens=False).ids
    assert result["input_ids"].tolist() == [ids]
    assert result["mm_token_type_ids"].tolist() == [[int(token == tokens.token_to_id(marker)) for token in ids]]
    assert result["attention_mask"].all()
    with pytest.raises(ValueError, match="one image per"):
        processor(_PROMPT, images=images[:1])
    with pytest.raises(ValueError, match="max_soft_tokens"):
        processor(_PROMPT, images=images, max_soft_tokens=1)



def test_patches_config_round_trip(tmp_path):
    from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4VisionConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    group = Gemma4VisionConfig.VisionPatchConfig(edge=8, pooling_kernel=1, positions=5120)
    typed = Gemma4VisionConfig(patches=group)
    typed.save_pretrained(tmp_path)
    assert Gemma4VisionConfig.from_pretrained(tmp_path).patches == group
    for vision in (group.to_checkpoint(), {"patches": group}):
        source = {"model_type": "gemma4", "vision_config": vision}
        runtime = model_dimensions(source)
        assert runtime["vision_config"]["patches"] == group
        assert checkpoint_dimensions(runtime, source=source)["vision_config"] == group.to_checkpoint()
