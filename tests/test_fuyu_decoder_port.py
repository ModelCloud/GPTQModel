# SPDX-License-Identifier: Apache-2.0
import torch
import transformers

from gptqmodel.models.ports.fuyu import FuyuConfig, FuyuForCausalLM
from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf


def test_patch_prefill_cached_decode_and_generation():
    params = {"text_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                                   "num_attention_heads": 4, "vocab_size": 48},
                  "image_token_id": 40, "patch_size": 2, "attn_implementation": "eager"}
    ref = transformers.FuyuForCausalLM(transformers.FuyuConfig(**params)).eval()
    local = FuyuForCausalLM(FuyuConfig(**params)).eval()
    weights = {canonicalize_checkpoint_leaf(canonicalize_attn_key(k)): v for k, v in ref.state_dict().items()}
    local.load_state_dict(weights, strict=True)
    ids = torch.tensor([[1, 40, 40, 3]])
    image = torch.randn(2, 12)
    predictions = []
    for model in (ref, local):
        outputs = model(ids, pixel_values=image, use_cache=True)
        if model is ref:
            next_token = model(ids[:, -1:], past_key_values=outputs.past_key_values)
        else:
            next_token = model(ids[:, -1:], cache=outputs.cache)
        encoded = model.model.get_image_features(image)
        projected = model(ids, mm_encoder_outputs={"image": encoded})
        torch.testing.assert_close(projected.logits, outputs.logits)
        predictions.append((outputs.logits, next_token.logits,
                            model.generate(ids, pixel_values=image, max_new_tokens=3)))
    for actual, expected in zip(*predictions):
        torch.testing.assert_close(actual, expected)


def test_release_decoder_parameters_in_outer_config():
    config = FuyuConfig(text_config={"model_type": "persimmon"}, hidden_size=256, num_attention_heads=8,
                        num_hidden_layers=4, rope_theta=25000, eos_token_id=71013)
    assert config.text_config.rope_parameters["rope_theta"] == 25000
    assert config.text_config.eos_token_id == 71013
    assert config.text_config.num_hidden_layers == 4


def test_patch_order_padding_and_batch_tokens_match_reference():
    import numpy as np
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor, FuyuProcessor
    from gptqmodel.models.ports.runtime import TokenizersBackend

    vocab = {"<unk>": 0, "<s>": 1, "dog": 2, "|SPEAKER|": 3, "|NEWLINE|": 4, "<0x04>": 5}
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                        pad_token="<unk>", unk_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["|SPEAKER|", "|NEWLINE|", "<s>", "<0x04>"]})

    images = [np.arange(h*w*3, dtype=np.uint8).reshape(h, w, 3) for h, w in ((31, 61), (67, 20))]
    options = {"text": ["dog", "dog"], "images": images, "return_legacy_image_output": False, "return_tensors": "pt"}
    local = FuyuProcessor(FuyuImageProcessor(), tokenizer)(**options)
    assert local.input_ids.tolist() == [
        [3, 3, 3, 4, 3, 3, 3, 4, 1, 2, 5],
        [0, 0, 3, 4, 3, 4, 3, 4, 1, 2, 5],
    ]
    assert torch.equal(local.attention_mask, local.input_ids.ne(0))
    # Patches are row-major RGB, with raw-intensity 1 right/bottom padding.
    expected = []
    for image in images:
        h, w, _ = image.shape
        padded = np.pad(image, ((0, -h % 30), (0, -w % 30), (0, 0)), constant_values=1)
        for y in range(0, h, 30):
            for x in range(0, w, 30):
                expected.append(padded[y:y+30, x:x+30].reshape(-1))
    torch.testing.assert_close(local.pixel_values, torch.tensor(np.stack(expected)).float() / 127.5 - 1)


def test_patch_values_follow_image_options():
    from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor

    processor = FuyuImageProcessor(do_rescale=False, do_normalize=False)
    pixels = torch.full((3, 30, 30), 0.25)
    raw = processor(pixels, return_tensors="pt").pixel_values
    torch.testing.assert_close(raw, pixels.reshape(1, -1))
    adjusted = processor(pixels, do_rescale=True, rescale_factor=2., do_normalize=True,
                         image_mean=[0., .25, .5], image_std=[.25] * 3, return_tensors="pt")
    torch.testing.assert_close(adjusted.pixel_values.view(-1, 3), torch.tensor([2., 1., 0.]).expand(900, -1))
    torch.testing.assert_close(pixels, torch.full_like(pixels, .25))


def test_fuyu_patch_grid_resize_options():
    from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor

    pixels = torch.ones(3, 60, 60)
    small = {"height": 30, "width": 30}
    processor = FuyuImageProcessor(size=small)
    assert processor(pixels, do_resize=False, return_tensors="pt").pixel_values.shape == (4, 2700)
    assert processor(pixels, return_tensors="pt").pixel_values.shape == (1, 2700)
    raw = FuyuImageProcessor(do_resize=False, size=small)
    assert raw(pixels, return_tensors="pt").pixel_values.shape == (4, 2700)
    assert FuyuImageProcessor()(pixels, size=small, return_tensors="pt").pixel_values.shape == (1, 2700)
