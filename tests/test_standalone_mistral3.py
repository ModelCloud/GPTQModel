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
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration, PixtralImageProcessor, PixtralProcessor

    from tests.test_standalone_gemma4_unified import _media_tokenizer

    torch.manual_seed(834)
    config = Mistral3Config(
        text_config={
            "model_type": "mistral",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 96,
            "sliding_window": None,
            "eos_token_id": None,
            "tie_word_embeddings": False,
        },
        vision_config={
            "model_type": "pixtral",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 2,
            "image_size": 16,
            "hidden_act": "silu",
        },
        spatial_merge_size=2,
        image_token_index=3,
        vision_feature_layer=-1,
        tie_word_embeddings=False,
    )
    source = root / "source"
    Mistral3ForConditionalGeneration(config).half().eval().save_pretrained(source, max_shard_size="16KB")
    processor = PixtralProcessor(
        image_processor=PixtralImageProcessor(size={"longest_edge": 12}),
        tokenizer=_media_tokenizer(),
        patch_size=2,
        spatial_merge_size=2,
        image_token="<image>",
        image_break_token="<boi>",
        image_end_token="<eoi>",
    )
    processor.save_pretrained(source)
    for i, sizes in enumerate(([(8, 12)], [(4, 8), (8, 4)], [(12, 4)])):
        images = [torch.randint(0, 256, (3, h, w), dtype=torch.uint8) for h, w in sizes]
        prompt = processor(
            images=images, text=["read " + " ".join(["<image>"] * len(images)) + " here"], return_tensors="pt"
        )
        save_file(dict(prompt), root / f"prompt{i}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_packed_mistral3_image_requests(tmp_path, device):
    from safetensors.torch import load_file

    _source(tmp_path)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for name in expected:
        torch.testing.assert_close(
            actual[name], expected[name], atol=0 if name == "tokens" else 0.002, rtol=0 if name == "tokens" else 0.004
        )


def test_mistral_small_31_release_schema():
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index, _source_shapes
    from gptqmodel_torch.mistral3 import StandaloneMistral3

    config = {
        "model_type": "mistral3",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64, "zero_point": True},
        "text_config": {
            "model_type": "mistral",
            "hidden_size": 5120,
            "intermediate_size": 32768,
            "head_dim": 128,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 40,
            "vocab_size": 131072,
            "sliding_window": None,
        },
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "patch_size": 14,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "hidden_act": "silu",
        },
    }
    with torch.device("meta"):
        model = StandaloneMistral3(config)
    shapes, _ = _source_shapes(model)
    release = {}
    for key, shape in shapes.items():
        if key.startswith("model.language_model."):
            key = "language_model.model." + key.removeprefix("model.language_model.")
        elif key.startswith("model."):
            key = key.removeprefix("model.")
        else:
            key = "language_model." + key
        key = key.replace("language_model.model.token_embedding.", "language_model.model.embed_tokens.")
        key = key.replace(".self_attn.q.", ".self_attn.q_proj.").replace(".self_attn.k.", ".self_attn.k_proj.")
        key = key.replace(".self_attn.v.", ".self_attn.v_proj.").replace(".self_attn.out.", ".self_attn.o_proj.")
        key = key.replace(".mlp.gate.", ".mlp.gate_proj.").replace(".mlp.up.", ".mlp.up_proj.")
        key = key.replace(".mlp.down.", ".mlp.down_proj.")
        if key.startswith("vision_tower.transformer.layers."):
            key = key.replace(".input_layernorm.", ".attention_norm.")
            key = key.replace(".self_attn.", ".attention.")
            key = key.replace(".mlp.", ".feed_forward.")
            key = key.replace(".feed_forward.gate.", ".feed_forward.gate_proj.")
            key = key.replace(".feed_forward.up.", ".feed_forward.up_proj.")
            key = key.replace(".feed_forward.down.", ".feed_forward.down_proj.")
        release[key.replace(".post_attn_layernorm.", ".post_attention_layernorm.")] = shape
    assert _model_index(CheckpointIndexView(release), model).refs == shapes
    assert release["multi_modal_projector.patch_merger.merging_layer.weight"] == (1024, 4096)
    # mistralai/Mistral-Small-3.1-24B-Instruct-2503, revision 6422280d08bb8453a133c022ef110d6fdef41559.
    assert len(release) == 585
    inventory = json.dumps(release, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(inventory).hexdigest() == "692f2dedcfc05920a6eb567f7383f2971840df7825ab55d51ec2c92687477910"
