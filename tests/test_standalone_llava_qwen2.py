# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Apple FastVLM and CLIP-backed LLaVA-Qwen2 with expanded paged prompts."""

import subprocess
import sys

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig


def _source(root, tower):
    from PIL import Image
    from safetensors.torch import save_file

    from gptqmodel.models.definitions.llava_qwen2 import LlavaQwen2QModel
    from tests.test_llava_qwen2_local_port import _model, _write_tokenizer

    kwargs = (
        {}
        if tower == "mobileclip"
        else {
            "image_aspect_ratio": "anyres",
            "image_grid_pinpoints": [[32, 16]],
            "mm_patch_merge_type": "spatial_unpad",
        }
    )
    if tower == "clip_s2":
        kwargs = {"s2": True, "s2_scales": "16,32", "mm_hidden_size": 64}
        tower = "clip"
    model = _model(tower, **kwargs).half().eval()
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    tok = _write_tokenizer(root / "source")
    proc = LlavaQwen2QModel.loader.load_processor(root / "source", config=model.config, tokenizer=tok)
    proc.save(root / "source")
    for i, (h, w) in enumerate(((21, 30), (22, 34), (20, 31))):
        raw = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8)
        prompt = proc(
            text=["4 <image> 8" if i != 1 else "6 4 <image> 8"],
            images=[Image.fromarray(raw.numpy())],
            return_tensors="pt",
        )
        prompt["image_sizes"] = torch.tensor(prompt["image_sizes"])
        save_file(dict(prompt), root / f"prompt{i}.safetensors")


@pytest.mark.parametrize("tower", ["mobileclip", "clip", "clip_s2"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_flat_packed_media(tmp_path, device, tower):
    from safetensors.torch import load_file

    _source(tmp_path, tower)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for name in expected:
        torch.testing.assert_close(
            actual[name], expected[name], atol=0.002 if name != "tokens" else 0, rtol=0.004 if name != "tokens" else 0
        )


def test_apple_fastvlm_05b_release_schema():
    import hashlib
    import json

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.fastvlm.model import StandaloneLlavaQwen2

    cfg = {
        "model_type": "llava_qwen2",
        "architectures": ["LlavaQwen2ForCausalLM"],
        "mm_vision_tower": "mobileclip_l_1024",
        "mm_projector_type": "mlp2x_gelu",
        "mm_hidden_size": 3072,
        "hidden_size": 896,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "num_attention_heads": 14,
        "intermediate_size": 4864,
        "vocab_size": 151936,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneLlavaQwen2(cfg)
    shapes, _ = _source_shapes(model)
    # apple/FastVLM-0.5B@16375720c2d673fa583e57e9876afde27549c7d0 has the same 924 released
    # tensors; the runtime tree spells them with the canonical vocabulary, so the pinned digest
    # covers the canonical inventory after the released names are mapped onto it.
    assert len(shapes) == 924
    # The released inventory digest predates the canonical decoder norm spelling.
    assert any(".post_attn_layernorm." in key for key in shapes)
    assert not any(".post_attention_layernorm." in key for key in shapes)
    shapes = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
              for key, shape in shapes.items()}
    encoded = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == "be48da269c2a02b3e8ec781072319cb198887094c7f29924417bdc9f4b11b1db"
