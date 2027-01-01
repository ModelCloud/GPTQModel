# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real Gemma 3n processor, MobileNetV5, Conformer and interleaved decoding."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_gemma4_unified import _media_tokenizer


def _source(root):
    from safetensors.torch import save_file
    from transformers import Gemma3nAudioFeatureExtractor, Gemma3nProcessor, SiglipImageProcessor

    from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nConfig
    from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nForConditionalGeneration

    text = {
        "vocab_size": 96,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "intermediate_size": 96,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "hidden_size_per_layer_input": 32,
        "vocab_size_per_layer_input": 80,
        "altup_num_inputs": 3,
        "laurel_rank": 16,
        "num_kv_shared_layers": 2,
        "sliding_window": 5,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
        "final_logit_softcapping": 3.0,
    }
    audio = {
        "hidden_size": 32,
        "input_feat_size": 16,
        "conf_num_hidden_layers": 1,
        "conf_num_attention_heads": 4,
        "conf_reduction_factor": 2,
        "conf_attention_chunk_size": 4,
        "conf_attention_context_left": 3,
        "sscp_conv_channel_size": [8, 4],
        "vocab_offset": 5,
        "vocab_size": 2,
        "gradient_clipping": 1000.0,
    }
    vision = {
        "model_args": {"channel_multiplier": 0.03125, "msfa_output_resolution": 2},
        "hidden_size": 2048,
        "vocab_offset": 3,
        "vocab_size": 2,
    }
    config = Gemma3nConfig(
        text_config=text,
        audio_config=audio,
        vision_config=vision,
        vision_soft_tokens_per_image=4,
        audio_soft_tokens_per_image=4,
        image_token_id=3,
        audio_token_id=5,
        boi_token_id=6,
        eoi_token_id=7,
        boa_token_id=8,
        eoa_token_id=9,
    )
    torch.manual_seed(641)
    model = Gemma3nForConditionalGeneration(config).half().eval()
    with torch.no_grad():
        model.model.audio_tower.conformer[0].self_attn.attn.per_dim_scale.fill_(0.25)
        for layer in model.model.language_model.layers:
            layer.altup.correct_output_scale.fill_(0.7)
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2MB")))
    processor = Gemma3nProcessor(
        tokenizer=_media_tokenizer(),
        image_processor=SiglipImageProcessor(size={"height": 64, "width": 64}),
        feature_extractor=Gemma3nAudioFeatureExtractor(feature_size=16),
        image_seq_length=4,
        audio_seq_length=4,
    )
    processor.save_pretrained(root / "source")
    image = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    audio = np.sin(np.arange(1600, dtype=np.float32) * 0.18)
    for i, kwargs in enumerate(
        [
            {"text": ["read <image> here"], "images": [image]},
            {"text": ["read <audio> here"], "audio": [audio], "sampling_rate": 16000},
            {
                "text": ["read <image> <audio> here"],
                "images": [image.flip(-1)],
                "audio": [audio[::-1].copy()],
                "sampling_rate": 16000,
            },
        ]
    ):
        prompt = processor(**kwargs, return_tensors="pt")
        save_file(
            {k: v.contiguous() for k, v in prompt.items() if torch.is_tensor(v)}, root / f"prompt{i}.safetensors"
        )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_mobile_and_audio_decode(tmp_path, device):
    from safetensors.torch import load_file

    _source(tmp_path)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True,
            timeout=250,
        )
    got, want = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for key in got:
        torch.testing.assert_close(
            got[key], want[key], atol=0 if key == "tokens" else 0.003, rtol=0 if key == "tokens" else 0.005
        )


@pytest.mark.parametrize(
    "layers,shared,intermediate,count,digest",
    [
        (30, 10, 8192, 1556, "f3469e5670d271e6cbe3e7802232df81d9fc588ab89ab782478dbd662548332e"),
        (35, 15, 16384, 1676, "89823c10b72df740063ec53df85c0d8702f15f6318036f272aeb1e577a90bc10"),
    ],
)
def test_complete_release_schema(layers, shared, intermediate, count, digest):
    """Include every timm and Conformer parameter in the E2B-it/E4B-it release index."""
    import hashlib

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.gemma3n_composite import StandaloneGemma3n

    config = {
        "model_type": "gemma3n",
        "text_config": {
            "num_hidden_layers": layers,
            "num_kv_shared_layers": shared,
            "intermediate_size": intermediate,
        },
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneGemma3n(config)
    shapes, _ = _source_shapes(model)
    assert model.tied_weights
    keys = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm.") for key in shapes if key != "lm_head.weight"}
    for i in range(layers - shared, layers):
        for suffix in ("k_norm.weight", "k_proj.weight", "v_proj.weight"):
            keys.add(f"model.language_model.layers.{i}.self_attn.{suffix}")
    assert len(keys) == count
    assert hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest() == digest


def test_conformer_attention_config_preserves_flat_audio_checkpoints(tmp_path):
    from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nAudioConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    group = Gemma3nAudioConfig.ConformerAttnConfig(heads=2, chunk_size=3, context_left=4, context_right=1, logit_cap=16.0)
    wire = group.to_checkpoint()
    typed = Gemma3nAudioConfig(conformer_attention=group)
    assert typed.conformer_attention == Gemma3nAudioConfig(**wire).conformer_attention
    assert wire.keys().isdisjoint(vars(typed))
    typed.save(tmp_path)
    assert Gemma3nAudioConfig.load(tmp_path).conformer_attention == group
    assert typed.to_dict()["conf_conv_kernel_size"] == 5
    for audio in (wire, {"conformer_attention": group}):
        source = {"model_type": "gemma3n", "audio_config": audio}
        runtime = model_dimensions(source)
        assert runtime["audio_config"]["conformer_attention"] == group
        assert checkpoint_dimensions(runtime, source=source)["audio_config"] == wire
    empty = {"model_type": "gemma3n", "audio_config": {}}
    assert checkpoint_dimensions(model_dimensions(empty), source=empty) == empty


def test_subsampling_projection_checkpoint_round_trip(tmp_path):
    from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nAudioConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    group = Gemma3nAudioConfig.SubsamplingConvConfig(channels=[4, 2], kernels=[[3, 3], [2, 3]], strides=[[2, 1], [1, 2]])
    typed = Gemma3nAudioConfig(subsampling_conv=group)
    typed.save(tmp_path)
    assert Gemma3nAudioConfig.load(tmp_path).subsampling_conv == group
    for audio in (group.to_checkpoint(), {"subsampling_conv": group}):
        source = {"model_type": "gemma3n", "audio_config": audio}
        normalized = model_dimensions(source)
        assert normalized["audio_config"]["subsampling_conv"] == group
        assert checkpoint_dimensions(normalized, source=source)["audio_config"] == group.to_checkpoint()
