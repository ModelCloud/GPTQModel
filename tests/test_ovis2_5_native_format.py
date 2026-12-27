# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native-format Ovis2.5 checkpoints retain the original release's tensor names."""

import pytest
import torch
from transformers import Ovis2_5Config as ReferenceConfig
from transformers import Ovis2_5ForConditionalGeneration as ReferenceModel

from gptqmodel.models.definitions.ovis2_5 import Ovis2_5QModel
from gptqmodel.models.ports.native.auto import NativeForImageTextToText, NativeModel


@pytest.fixture
def source(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(77)
        config = ReferenceConfig(
            text_config={"model_type": "qwen3", "vocab_size": 88, "hidden_size": 32, "intermediate_size": 64,
                         "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                         "head_dim": 8, "pad_token_id": 0, "eos_token_id": 2},
            vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                           "num_attention_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
                           "image_size": 8, "window_size": 4, "max_position_embeddings": 16, "vocab_size": 19,
                           "layer_types": ["full_attention", "window_attention"]},
            image_token_id=64, video_token_id=65, image_start_token_id=66, image_end_token_id=67,
            video_start_token_id=68, video_end_token_id=69,
        )
        model = ReferenceModel(config).eval()
        model.save_pretrained(tmp_path)
        return model


@pytest.mark.parametrize("kind", ["image", "video"])
def test_native_checkpoint_forward_and_generation(source, tmp_path, kind):
    grid = torch.tensor([[1, 2, 2], [1, 4, 4]])
    patches = torch.linspace(-1, 1, steps=240).view(20, 12)
    marker, begin, end = (64, 66, 67) if kind == "image" else (65, 68, 69)
    ids = torch.tensor([[1, begin, marker, end, 5, begin, marker, marker, marker, marker, end, 3]])
    media = {"pixel_values" if kind == "image" else "pixel_values_videos": patches, f"{kind}_grid_thw": grid}
    base = NativeModel.load(tmp_path)
    native = NativeForImageTextToText.load(tmp_path)
    original_layout = Ovis2_5QModel.loader.load(tmp_path)
    from tests.test_standalone_llama import released_state_dict

    released = released_state_dict(source, native.state_dict())
    assert set(source.state_dict()) == set(released)
    for name, weights in source.state_dict().items():
        torch.testing.assert_close(released[name], weights, atol=0, rtol=0)
    with torch.inference_mode():
        expected = source(ids, **media)
        expected_tokens = source.generate(ids, max_new_tokens=3, do_sample=False, **media)
        torch.testing.assert_close(base(ids, **media).last_hidden_state,
                                   source.model(ids, **media).last_hidden_state, rtol=2e-5, atol=2e-6)
        for model in (native, original_layout):
            torch.testing.assert_close(model(ids, **media).logits, expected.logits, rtol=2e-5, atol=2e-6)
            assert torch.equal(model.generate(ids, max_new_tokens=3, do_sample=False, **media), expected_tokens)


def test_vision_only_registry_and_window_attention_outputs(source):
    from gptqmodel.models.ports.native.auto import NativeConfig

    config = NativeConfig.build("ovis2_5_vision", **{
        k: v for k, v in source.config.vision_config.to_dict().items() if k != "model_type"
    })
    reference = source.model.vision_tower
    local = NativeModel.build(config).eval()
    from tests.test_native_port_parity import _translate_oracle_tensors

    local.load_state_dict(_translate_oracle_tensors(reference.state_dict(), local.state_dict()), strict=True)
    grids = torch.tensor([[1, 4, 4], [1, 2, 2]])
    pixels = torch.arange(20 * 12, dtype=torch.float32).reshape(20, 12) / 240
    with torch.inference_mode():
        args = {"output_hidden_states": True, "output_attentions": True}
        reference.config._attn_implementation = "eager"
        expected = reference(pixels, grids, **args)
        actual = local(pixels, grids, **args)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)


def test_native_patch_processing_and_boundaries_match_public_processor():
    import numpy as np
    from PIL import Image
    from tokenizers import Tokenizer, models
    from transformers import Ovis2_5ImageProcessor as RefImage
    from transformers import Ovis2_5Processor as RefProcessor
    from transformers import Ovis2_5VideoProcessor as RefVideo
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.ovis2_5.native_processor import (
        Ovis2_5ImageProcessor,
        Ovis2_5Processor,
        Ovis2_5VideoProcessor,
    )

    special = {kind + "_token": "<|" + kind + "_pad|>" for kind in ("image", "video")}
    for kind in ("image", "video"):
        for boundary in ("start", "end"):
            special[f"{kind}_{boundary}_token"] = f"<ovis_{kind}_{boundary}>"
    vocab = {item: n for n, item in enumerate(("[UNK]", *special.values()))}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
                                        unk_token="[UNK]", model_specific_special_tokens=special)
    options = {"size": {"shortest_edge": 32 * 32, "longest_edge": 64 * 64}}
    from gptqmodel.models.ports.runtime import TokenizersBackend

    native_tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
                                         unk_token="[UNK]", model_specific_special_tokens=special)
    local = Ovis2_5Processor(Ovis2_5ImageProcessor(**options), native_tokenizer, Ovis2_5VideoProcessor(**options))
    reference = RefProcessor(RefImage(**options), tokenizer, RefVideo(**options))
    image = Image.fromarray(np.random.default_rng(30).integers(0, 255, (37, 47, 3), dtype=np.uint8))
    for kind, media in (("image", [image]), ("video", [[image, image, image]])):
        args = {kind + "s": media, "text": special[kind + "_token"], "return_tensors": "pt"}
        actual = local(**args)
        expected = reference(**args)
        assert actual.keys() == expected.keys()
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
