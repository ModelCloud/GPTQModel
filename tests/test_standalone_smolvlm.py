# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SmolVLM processor, packed image logits, and isolated late-join generation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _source(path):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        SmolVLMConfig,
        SmolVLMForConditionalGeneration,
        SmolVLMImageProcessor,
        SmolVLMProcessor,
        SmolVLMVideoProcessor,
    )

    torch.manual_seed(517)
    config = SmolVLMConfig(
        text_config={
            "model_type": "llama",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "bos_token_id": 1,
            "eos_token_id": None,
            "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 8,
            "patch_size": 2,
        },
        image_token_id=3,
        scale_factor=2,
        tie_word_embeddings=True,
    )
    model = SmolVLMForConditionalGeneration(config).half().eval()
    model.save_pretrained(path / "source", max_shard_size="48KB")
    metadata = path / "source" / "config.json"
    released = json.loads(metadata.read_text())
    released["text_config"].update(architectures=["VLlama3ForCausalLM"], is_llama_config=True)
    metadata.write_text(json.dumps(released))
    vocabulary = [
        "<pad>",
        "<s>",
        "<unk>",
        "<image>",
        "<fake_token_around_image>",
        "<global-img>",
        "<end_of_utterance>",
        "<video>",
        "read",
        "here",
        "hello",
        "world",
    ]
    vocab = {word: i for i, word in enumerate(vocabulary)}
    vocab.update({str(i): i for i in range(len(vocab), 64)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        additional_special_tokens=vocabulary[3:8],
        padding_side="left",
    )
    processor = SmolVLMProcessor(
        image_processor=SmolVLMImageProcessor(
            size={"longest_edge": 8}, max_image_size={"longest_edge": 8}, do_image_splitting=False
        ),
        tokenizer=tokenizer,
        video_processor=SmolVLMVideoProcessor(),
        image_seq_len=4,
    )
    processor.save_pretrained(path / "source")
    pictures = [
        [torch.randint(0, 256, (3, 8, 5), dtype=torch.uint8)],
        [torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8), torch.randint(0, 256, (3, 6, 8), dtype=torch.uint8)],
    ]
    texts = ["read <image> here", "read <image> here <image>"]
    for i, (text, images) in enumerate([([texts[0]], [pictures[0]]), ([texts[1]], [pictures[1]]), (texts, pictures)]):
        prompt = processor(text=text, images=images, padding=True, return_tensors="pt")
        values = {
            k: v.contiguous()
            for k, v in prompt.items()
            if k in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask")
        }
        with torch.inference_mode():
            baseline = model(**values, use_cache=False).logits.float()
        save_file(values, path / f"prompt{i}.safetensors")
        save_file({"logits": baseline}, path / f"dense{i}.safetensors")


@torch.inference_mode()
def _worker(mode, root, device):
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(root / "source", root / "packed", group_size=16)
        model = load_checkpoint(root / "packed", device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float16),
            placement=PlacementConfig(device=device),
            attn=EagerAttn(),
        ).model.eval()
    prompts = [load_file(root / f"prompt{i}.safetensors", device=device) for i in range(3)]
    results = {}
    for i, p in enumerate(prompts):
        if mode == "standalone":
            features = model.get_image_features(p["pixel_values"], p["pixel_attention_mask"]).flatten(0, 1)
        else:
            features = torch.cat(
                model.model.get_image_features(p["pixel_values"], p["pixel_attention_mask"]).pooler_output
            )
        results[f"features{i}"] = features.float()
        out = model(**p, use_cache=True)
        results[f"prompt{i}"] = out.logits[p["attention_mask"].bool()].float()
        ids = torch.full((len(p["input_ids"]), 1), 8, device=device)
        mask = torch.cat((p["attention_mask"], torch.ones_like(ids)), dim=-1)
        results[f"decode{i}"] = model(
            input_ids=ids, attention_mask=mask, cache=out.cache, use_cache=True
        ).logits.float()
    masked = dict(prompts[0])
    masked["pixel_attention_mask"] = masked["pixel_attention_mask"].clone()
    masked["pixel_attention_mask"][:, :, -2:, :] = 0
    masked["pixel_attention_mask"][:, :, :, -2:] = 0
    results["masked_prompt"] = model(**masked).logits.float()
    assert (results["masked_prompt"][:, -1] - results["prompt0"][-1]).abs().max() > 1e-4
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        events = {0: [], 1: []}
        for i, p in enumerate(prompts[:2]):
            engine.submit(i, p["input_ids"][0].tolist(), processor_inputs=p, max_new_tokens=4)
            for rid, token, _ in engine.step():
                events[rid].append(token)
        while len(events[1]) < 4:
            for rid, token, _ in engine.step():
                events[rid].append(token)
        results["tokens"] = torch.tensor(list(events.values()))
    else:
        results["tokens"] = torch.cat(
            [model.generate(**p, max_new_tokens=4, do_sample=False, eos_token_id=None)[:, -4:] for p in prompts[:2]]
        )
    save_file({k: v.cpu().contiguous() for k, v in results.items()}, root / f"{mode}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_real_processor_sharded_checkpoint_and_paged_decode(tmp_path, device):
    from safetensors.torch import load_file

    pytest.importorskip("num2words", reason="required by SmolVLMProcessor")
    _source(tmp_path)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_smolvlm", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    got, want = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for k in got:
        torch.testing.assert_close(
            got[k], want[k], atol=0 if k == "tokens" else 0.0015, rtol=0 if k == "tokens" else 0.004
        )
    for i in range(3):
        dense = load_file(tmp_path / f"dense{i}.safetensors")["logits"]
        valid = load_file(tmp_path / f"prompt{i}.safetensors")["attention_mask"].bool()
        assert (got[f"prompt{i}"] - dense[valid]).square().mean().sqrt() < 0.025


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
