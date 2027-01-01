# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import subprocess
import sys

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig


def _source(root):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.fuyu import FuyuConfig, FuyuForCausalLM
    from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor, FuyuProcessor
    from gptqmodel.models.ports.runtime import TokenizersBackend

    config = FuyuConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=96,
        image_token_id=3,
        patch_size=4,
        rope_theta=25000,
    )
    torch.manual_seed(841)
    model = FuyuForCausalLM(config).half().eval()
    source = root / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="16KB")))
    # Adept's released language dimensions are present on the outer config.
    raw = json.loads((source / "config.json").read_text())
    raw["text_config"] = {"model_type": "persimmon"}
    raw.update(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=96,
        rope_theta=25000,
    )
    (source / "config.json").write_text(json.dumps(raw))
    names = ["<unk>", "<s>", "dog", "|SPEAKER|", "|NEWLINE|", "<0x04>"] + [str(i) for i in range(6, 96)]
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({name: i for i, name in enumerate(names)}, unk_token="<unk>")),
        pad_token="<unk>",
        unk_token="<unk>",
    )
    processor = FuyuProcessor(FuyuImageProcessor(patch_size={"height": 4, "width": 4}), tokenizer)
    processor.save(source)
    for i, (h, w) in enumerate(((8, 12), (9, 6), (7, 4))):
        pix = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
        p = processor(images=[pix], text=["dog"], return_legacy_image_output=i % 2 == 0, return_tensors="pt")
        save_file(dict(p), root / f"prompt{i}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_fuyu_packed_media(tmp_path, device):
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
            actual[name], expected[name], atol=0.002 if name != "tokens" else 0, rtol=0.004 if name != "tokens" else 0
        )


def test_fuyu_8b_release_schema():
    from gptqmodel_torch.checkpoint import _source_shapes, runtime_checkpoint_key_map
    from gptqmodel_torch.fuyu import StandaloneFuyu

    # The released checkpoint keeps the original Persimmon/Fuyu spellings.
    released = (
        (".token_embedding.", ".embed_tokens."),
        (".self_attn.fused_qkv.", ".self_attn.query_key_value."),
        (".self_attn.out.", ".self_attn.dense."),
        (".self_attn.q_norm.", ".self_attn.q_layernorm."),
        (".self_attn.k_norm.", ".self_attn.k_layernorm."),
        (".mlp.up.", ".mlp.dense_h_to_4h."),
        (".mlp.down.", ".mlp.dense_4h_to_h."),
    )
    with torch.device("meta"):
        model = StandaloneFuyu(
            {
                "model_type": "fuyu",
                "text_config": {"model_type": "persimmon"},
                "rope_theta": 25000,
                "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64, "zero_point": True},
            }
        )
    shapes, _ = _source_shapes(model)
    release = {}
    for key, shape in shapes.items():
        if key.startswith("model.language_model."):
            key = "language_model.model." + key.removeprefix("model.language_model.")
        elif key.startswith("model."):
            key = key.removeprefix("model.")
        else:
            key = "language_model." + key
        for runtime, published in released:
            key = key.replace(runtime, published)
        release[key] = shape
    assert release["vision_embed_tokens.weight"] == (4096, 2700)
    mapped = runtime_checkpoint_key_map(model, release)
    assert set(mapped.values()) == set(shapes)
    assert {mapped[key]: shape for key, shape in release.items()} == shapes
    assert len(release) == 582
    assert (
        hashlib.sha256("\n".join(sorted(release)).encode()).hexdigest()
        == "c4db7d0414e7c1b7b34747325e49d406c7d0d7b959a4f2166961a95f0f659c1d"
    )
