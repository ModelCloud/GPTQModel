# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AriaConfig as RefConfig
from transformers import AriaForConditionalGeneration as RefModel
from transformers import AriaImageProcessor as RefImageProcessor

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.aria import AriaQModel
from gptqmodel.models.ports.aria.processing import AriaImageProcessor, AriaProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend


PHOTO = Path(__file__).parent / "models" / "ovis" / "10016.jpg"


def tiny_config():
    return RefConfig(
        vision_config={
            "image_size": 16,
            "patch_size": 4,
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
        },
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "intermediate_size": 32,
            "moe_num_experts": 4,
            "moe_topk": 2,
            "moe_num_shared_experts": 1,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        projector_patch_to_query_dict={16: 4},
        image_token_index=9,
        attn_implementation="eager",
    )


def image_processor():
    vocab = {str(i): i for i in range(64) if i not in (0, 1, 2, 3, 9)}
    vocab.update({"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "<|img|>": 9})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = TokenizersBackend(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        image_token="<|img|>",
        additional_special_tokens=["<|img|>"],
    )
    template = "{% for m in messages %}{% for c in m.content %}{{ '<|img|>' if c.type == 'image' else c.text }}{% endfor %}{% endfor %}"
    return AriaProcessor(
        AriaImageProcessor(max_image_size=16, min_image_size=8), tok, size_conversion={16: 4}, chat_template=template
    )


@pytest.mark.parametrize("split", [False, True])
def test_image_preprocessing_matches_reference(split):
    with Image.open(PHOTO) as image:
        opts = {"max_image_size": 490, "split_image": split}
        actual = AriaImageProcessor(**opts)(image, return_tensors="pt")
        ref = RefImageProcessor(**opts)(image, return_tensors="pt")
    for name in ("pixel_values", "pixel_mask", "num_crops"):
        torch.testing.assert_close(actual[name], ref[name], atol=0, rtol=0)


@pytest.mark.parametrize("original", [False, True])
def test_real_image_generation_and_checkpoint_layout(tmp_path, original):
    with torch.random.fork_rng(), torch.inference_mode(), Image.open(PHOTO) as photo:
        torch.manual_seed(13)
        ref = RefModel(tiny_config()).eval()
        ref.save_pretrained(tmp_path, save_original_format=original)
        local, status = AriaQModel.loader.load(
            tmp_path, output_loading_info=True, attn_implementation="eager"
        )
        assert not any(status.values())
        proc = image_processor()
        proc.save(tmp_path)
        restored = AriaProcessor.load(tmp_path)
        batch = restored(images=[photo], text=["[BOS] <|img|> 4"], return_tensors="pt")
        assert batch.input_ids.tolist() == [[1, 9, 9, 9, 9, 4]]
        ref_img = ref.get_image_features(batch.pixel_values, batch.pixel_mask)
        local_img = local.get_image_features(batch.pixel_values, batch.pixel_mask)
        torch.testing.assert_close(local_img.pooler_output, ref_img.pooler_output, atol=1e-6, rtol=1e-5)
        assert ref_img.pooler_output.abs().max().item() > 0
        actual = local(**batch).logits
        torch.testing.assert_close(actual, ref(**batch).logits, atol=1e-6, rtol=1e-5)
        full = local.generate(**batch, max_new_tokens=2, do_sample=False)
        torch.testing.assert_close(full, ref.generate(**batch, max_new_tokens=2, do_sample=False))
        other = batch.copy()
        other["pixel_values"] = -batch.pixel_values
        assert not torch.equal(actual[:, -1], local(**other).logits[:, -1])


@pytest.mark.parametrize("processor_rows", [False, True], ids=["conversation", "mixed_processor_rows"])
def test_image_calibration_packs_decoder_and_reloads(tmp_path, processor_rows):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization import AWQConfig

    src, dst = tmp_path / "source", tmp_path / "packed"
    RefModel(tiny_config()).save_pretrained(src, save_original_format=True)
    proc = image_processor()
    proc.save(src)
    cfg = AWQConfig(
        placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload'))
    )
    wrapper = GPTQModel.load(
        str(src), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    with Image.open(PHOTO) as photo:
        batch = proc(images=photo, text="1 <|img|> 4 5 6 7", return_tensors="pt")
    samples = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": str(PHOTO)},
                    {"type": "text", "text": text},
                ],
            }
        ]
        for text in ("4 5 6 7", "7 6 5 4")
    ]
    if processor_rows:
        samples = [dict(batch), {"input_ids": torch.tensor([[4, 5, 6, 7]])}]
    wrapper.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    packed = {k for k, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    assert len(packed) == 38
    assert all(name.startswith("model.language_model.layers.") for name in packed)
    wrapper.save(str(dst))
    restored = GPTQModel.load(
        str(dst), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    with torch.inference_mode():
        batch["pixel_values"] = batch["pixel_values"].half()
        before = wrapper.model(**batch).logits
        assert torch.isfinite(before).all()
        torch.testing.assert_close(restored.model(**batch).logits, before, rtol=0, atol=0)
