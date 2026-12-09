# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeepSeek-VL generation against a native backend with processor tensors."""

import pytest
import torch

from tests.test_standalone_llava import _check_in_worker


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_import_blocked_deepseek_vl(tmp_path, device):
    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        DeepseekVLConfig,
        DeepseekVLForConditionalGeneration,
        DeepseekVLImageProcessor,
        DeepseekVLProcessor,
        PreTrainedTokenizerFast,
    )

    torch.manual_seed(289)
    cfg = DeepseekVLConfig(
        text_config={
            "model_type": "llama",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "eos_token_id": None,
            "pad_token_id": 0,
            "tie_word_embeddings": True,
        },
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 8,
            "patch_size": 2,
        },
        image_token_id=3,
        tie_word_embeddings=device == "cuda",
    )
    model = DeepseekVLForConditionalGeneration(cfg).half().eval()
    with torch.no_grad():
        for layer in (model.model.aligner.linear1, model.model.aligner.linear2):
            layer.weight.normal_(std=0.12)
    model.save_pretrained(tmp_path / "source", max_shard_size="48KB")
    vocab = {"<pad>": 0, "<s>": 1, "<unk>": 2, "<image>": 3, "read": 4, "image": 5}
    vocab.update({str(i): i for i in range(6, 64)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        pad_token="<pad>",
        extra_special_tokens={"image_token": "<image>"},
    )
    processor = DeepseekVLProcessor(
        tokenizer=tokenizer,
        image_processor=DeepseekVLImageProcessor(min_size=2, size={"height": 8, "width": 8}),
        num_image_tokens=16,
    )
    processor.save_pretrained(tmp_path / "source")
    raw = torch.randint(0, 256, (3, 7, 8), dtype=torch.uint8)
    prompt = processor(images=[raw], text=["read <image> image"], return_tensors="pt")
    assert (prompt.input_ids == 3).sum() == 16
    save_file({"input_ids": prompt.input_ids, "pixel_values": prompt.pixel_values}, tmp_path / "prompt.safetensors")
    for mode in ("standalone", "reference"):
        _check_in_worker(mode, tmp_path, device)
    got = load_file(tmp_path / "standalone.safetensors")
    want = load_file(tmp_path / "reference.safetensors")
    for key in got:
        torch.testing.assert_close(
            got[key], want[key], atol=0 if key == "greedy" else 1.2e-3, rtol=0 if key == "greedy" else 4e-3
        )
