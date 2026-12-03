# SPDX-License-Identifier: Apache-2.0
import torch
import transformers

from gptqmodel.models.ports.fuyu import FuyuConfig, FuyuForCausalLM


def test_patch_prefill_cached_decode_and_generation():
    params = {"text_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                                   "num_attention_heads": 4, "vocab_size": 48},
                  "image_token_id": 40, "patch_size": 2, "attn_implementation": "eager"}
    ref = transformers.FuyuForCausalLM(transformers.FuyuConfig(**params)).eval()
    local = FuyuForCausalLM(FuyuConfig(**params)).eval()
    local.load_state_dict(ref.state_dict(), strict=True)
    ids = torch.tensor([[1, 40, 40, 3]])
    image = torch.randn(2, 12)
    predictions = []
    for model in (ref, local):
        outputs = model(ids, pixel_values=image, use_cache=True)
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
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor, FuyuProcessor

    vocab = {"<unk>": 0, "<s>": 1, "dog": 2, "|SPEAKER|": 3, "|NEWLINE|": 4, "<0x04>": 5}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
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
