# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import subprocess
import sys

import pytest
import torch


def _source(root):
    from safetensors.torch import save_file
    from transformers import Lfm2VlConfig, Lfm2VlForConditionalGeneration, Lfm2VlImageProcessor, Lfm2VlProcessor

    from tests.test_standalone_gemma4_unified import _media_tokenizer

    torch.manual_seed(236)
    config = Lfm2VlConfig(
        text_config={
            "model_type": "lfm2",
            "vocab_size": 96,
            "hidden_size": 32,
            "intermediate_size": 64,
            "block_multiple_of": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_types": ["conv", "full_attention", "conv"],
            "eos_token_id": None,
        },
        vision_config={
            "model_type": "siglip2_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_patches": 16,
            "patch_size": 2,
            "vision_use_head": False,
        },
        projector_hidden_size=64,
        image_token_id=3,
    )
    model = Lfm2VlForConditionalGeneration(config).half().eval()
    model.save_pretrained(root / "source", max_shard_size="16KB")
    processor = Lfm2VlProcessor(
        Lfm2VlImageProcessor(
            encoder_patch_size=2, min_image_tokens=2, max_image_tokens=12, tile_size=8, do_image_splitting=False
        ),
        _media_tokenizer(),
    )
    processor.save_pretrained(root / "source")
    for i, sizes in enumerate(([(8, 12)], [(4, 8), (8, 4)], [(12, 4)])):
        images = [torch.randint(0, 256, (3, h, w), dtype=torch.uint8) for h, w in sizes]
        values = processor(
            images=[images],
            text=["read " + " ".join(["<image>"] * len(images)) + " here"],
            use_image_special_tokens=False,
            return_tensors="pt",
        )
        save_file(dict(values), root / f"prompt{i}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_lfm2_vl_packed_media(tmp_path, device):
    from safetensors.torch import load_file

    _source(tmp_path)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for key in expected:
        torch.testing.assert_close(
            actual[key], expected[key], atol=0 if key == "tokens" else 0.002, rtol=0 if key == "tokens" else 0.004
        )


@pytest.mark.parametrize(
    "width,ffn,vision,vision_ffn,heads,depth,count,digest",
    [
        (1024, 6656, 768, 3072, 12, 12, 351, "7ed61f677c9d67e2a85df936327d8115d4b620c06771403602edcbd3c51b89f0"),
        (2048, 12288, 1152, 4304, 16, 26, 575, "8fd23868df3b1128af1f1dbc9079d39c277532da75847937906287aa5dbade6a"),
    ],
    ids=["450M", "1.6B"],
)
def test_liquidai_release_headers(width, ffn, vision, vision_ffn, heads, depth, count, digest):
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _source_shapes
    from gptqmodel_torch.lfm2_vl import StandaloneLfm2Vl

    config = {
        "model_type": "lfm2_vl",
        "text_config": {
            "model_type": "lfm2",
            "hidden_size": width,
            "intermediate_size": ffn,
            "num_attention_heads": width // 64,
            "num_key_value_heads": 8,
            "num_hidden_layers": 16,
            "vocab_size": 65536,
            "full_attn_idxs": [2, 5, 8, 10, 12, 14],
        },
        "vision_config": {
            "hidden_size": vision,
            "intermediate_size": vision_ffn,
            "num_attention_heads": heads,
            "num_hidden_layers": depth,
            "num_patches": 256,
            "patch_size": 16,
            "vision_use_head": False,
        },
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneLfm2Vl(config)
    shapes, _ = _source_shapes(model)
    shapes.pop("lm_head.weight")
    release = {}
    for name, shape in shapes.items():
        name = name.replace("model.vision_tower.", "model.vision_tower.vision_model.")
        name = (
            name.replace(".mlp.gate.", ".mlp.w1.")
            .replace(".mlp.up.", ".mlp.w3.")
            .replace(".mlp.down.", ".mlp.w2.")
        )
        release[name] = shape
    assert model.normalize_checkpoint_index(CheckpointIndexView(release)).refs == shapes
    assert len(release) == count
    assert hashlib.sha256(json.dumps(release, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
