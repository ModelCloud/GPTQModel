# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare real CLIP pixels, quantized Llama logits and image-conditioned decode."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _check_in_worker(mode, root, device):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_llava", mode, str(root), device],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=180,
    )


def _source(root, strategy):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        CLIPImageProcessor,
        LlavaConfig,
        LlavaForConditionalGeneration,
        LlavaProcessor,
        PreTrainedTokenizerFast,
    )

    torch.manual_seed(193)
    config = LlavaConfig(
        vision_config={
            "model_type": "clip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 8,
            "patch_size": 2,
        },
        text_config={
            "model_type": "llama",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "eos_token_id": None,
            "pad_token_id": 0,
            "tie_word_embeddings": strategy == "full",
        },
        vision_feature_layer=[-2, -1] if strategy == "full" else -2,
        vision_feature_select_strategy=strategy,
        image_token_index=3,
        image_seq_length=16,
    )
    model = LlavaForConditionalGeneration(config).half().eval()
    with torch.no_grad():
        # Half-precision checkpoint with an observable image contribution.
        for layer in (model.model.multi_modal_projector.linear_1, model.model.multi_modal_projector.linear_2):
            layer.weight.normal_(std=0.12)
    model.save_pretrained(root / "source", save_original_format=strategy == "default", max_shard_size="48KB")
    vocab = {"<pad>": 0, "<s>": 1, "<unk>": 2, "<image>": 3, "read": 4, "image": 5}
    vocab.update({str(i): i for i in range(6, 64)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        additional_special_tokens=["<image>"],
    )
    processor = LlavaProcessor(
        tokenizer=tok,
        image_processor=CLIPImageProcessor(size={"shortest_edge": 8}, crop_size={"width": 8, "height": 8}),
        patch_size=2,
        vision_feature_select_strategy=strategy,
        num_additional_image_tokens=1,
    )
    processor.save_pretrained(root / "source")
    pixels = torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8)
    prompt = processor(images=[pixels], text=["read <image> image"], return_tensors="pt")
    save_file({"input_ids": prompt.input_ids, "pixel_values": prompt.pixel_values}, root / "prompt.safetensors")


@torch.inference_mode()
def _worker(mode, root, device):
    from safetensors.torch import load_file, save_file

    from tests.test_standalone_llama import _block_model_dependencies

    torch.set_num_threads(1)
    is_llama4 = json.loads((root / "source" / "config.json").read_text())["model_type"] == "llama4"
    if mode == "standalone":
        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(root / "source", root / "packed", group_size=16)
        model = load_checkpoint(root / "packed", device=device, dtype=torch.float16)
        head = model.language_model.lm_head if is_llama4 else model.lm_head
        assert (head.weight is model.get_input_embeddings().weight) == model.tied_weights
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
        ).model.eval()
        language = model.language_model if is_llama4 else model.model.language_model
        assert any(isinstance(m, BaseQuantLinear) for m in language.modules())
    values = load_file(root / "prompt.safetensors")
    ids, pixels = values["input_ids"].to(device), values["pixel_values"].to(device)
    if is_llama4:
        pixels = pixels.half()
    results = {}
    vision_wrapper = model if mode == "standalone" or is_llama4 else model.model
    features = vision_wrapper.get_image_features(pixels)
    if mode == "reference":
        features = torch.stack(tuple(features.pooler_output))
    results["features"] = features.float()
    logits = model(input_ids=ids, pixel_values=pixels, use_cache=False).logits
    results["prompt"] = logits.float()
    results["batched"] = model(
        input_ids=ids.repeat(2, 1), pixel_values=torch.cat((pixels, pixels.flip(-1)))
    ).logits.float()
    results["alternate"] = model(input_ids=ids, pixel_values=pixels.flip(-1)).logits.float()
    assert not torch.allclose(results["prompt"], results["alternate"], atol=1e-4, rtol=1e-4)
    results["text"] = model(input_ids=torch.tensor([[1, 4, 5]], device=device)).logits.float()
    prefix = model(input_ids=ids, pixel_values=pixels, use_cache=True)
    token = torch.tensor([[4]], device=device)
    results["decode"] = model(input_ids=token, cache=prefix.cache, use_cache=True).logits.float()
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        event_ids = {0: [], 1: []}
        for key, media in enumerate((pixels, pixels.flip(-1))):
            engine.submit(
                key, ids[0].tolist(), processor_inputs={"input_ids": ids, "pixel_values": media}, max_new_tokens=3
            )
            for rid, t, _ in engine.step():
                event_ids[rid].append(t)
        while len(event_ids[1]) < 3:
            for rid, t, _ in engine.step():
                event_ids[rid].append(t)
        results["greedy"] = torch.tensor([event_ids[0], event_ids[1]])
        with pytest.raises(ValueError, match="placeholder"):
            model(input_ids=ids[:, :2], pixel_values=pixels)
    else:
        results["greedy"] = torch.cat(
            [
                model.generate(input_ids=ids, pixel_values=p, do_sample=False, max_new_tokens=3, eos_token_id=None)[
                    :, -3:
                ]
                for p in (pixels, pixels.flip(-1))
            ]
        )
    save_file({key: value.cpu().contiguous() for key, value in results.items()}, root / (mode + ".safetensors"))


@pytest.mark.parametrize(
    ("strategy", "device"),
    [
        ("default", "cpu"),
        ("full", "cpu"),
        pytest.param(
            "default", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_import_blocked_llava_against_packed_production(tmp_path, strategy, device):
    from safetensors.torch import load_file

    _source(tmp_path, strategy)
    _check_in_worker("standalone", tmp_path, device)
    _check_in_worker("reference", tmp_path, device)
    got = load_file(tmp_path / "standalone.safetensors")
    want = load_file(tmp_path / "reference.safetensors")
    for key in got:
        torch.testing.assert_close(
            got[key], want[key], atol=0 if key == "greedy" else 1.2e-3, rtol=0 if key == "greedy" else 4e-3
        )


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
