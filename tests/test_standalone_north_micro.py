# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch


def _config():
    return {
        "architectures": ["CohereCompassForConditionalGeneration"],
        "model_type": "cohere_compass",
        "tie_word_embeddings": True,
        "image_token_id": 255031,
        "video_token_id": 255032,
        "text_config": {
            "model_type": "cohere_compass_text",
            "vocab_size": 262144,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "sliding_window": 4096,
            "logit_scale": 0.25,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 7,
            "rope_parameters": {
                "sliding_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [24, 20, 20],
                    "rope_type": "default",
                    "rope_theta": 50000,
                },
                "full_attention": None,
            },
        },
        "vision_config": {"model_type": "cohere_compass_vision", "out_hidden_size": 2048},
    }


def test_north_micro_release_header():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.cohere_compass_vl import StandaloneCohereCompass

    cfg = _config()
    cfg["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 64, "zero_point": True}
    with torch.device("meta"):
        model = StandaloneCohereCompass(cfg)
    shapes, _ = _source_shapes(model)
    shapes.pop("lm_head.weight")
    assert len(shapes) == 577
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "f36a269b76ff0cc9c495480699d8007083771bba22da961dfd2b8187c56df747"
    )


def _source(path):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        CohereCompassConfig,
        CohereCompassForConditionalGeneration,
        CohereCompassImageProcessor,
        CohereCompassProcessor,
        CohereCompassVideoProcessor,
        PreTrainedTokenizerFast,
    )

    cfg = _config()
    cfg.update(image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6)
    text = cfg["text_config"]
    text.update(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        sliding_window=6,
        eos_token_id=None,
    )
    text["rope_parameters"]["sliding_attention"]["mrope_section"] = [2, 1, 1]
    cfg["vision_config"].update(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=4,
        num_position_embeddings=36,
        deepstack_visual_indexes=[0, 1],
        patch_size=2,
        temporal_patch_size=2,
    )
    torch.manual_seed(639)
    model = CohereCompassForConditionalGeneration(CohereCompassConfig(**cfg)).half().eval()
    source = path / "source"
    model.save_pretrained(source, max_shard_size="32KB")
    words = ["<pad>", "<unk>", "read", "<|IMAGE_PAD|>", "<|VIDEO_PAD|>", "<|VISION_START|>", "<|VISION_END|>", "here"]
    words.extend(str(i) for i in range(8, 96))
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=words[0],
        unk_token=words[1],
        extra_special_tokens=dict(
            zip(("image_token", "video_token", "vision_start_token", "vision_end_token"), words[3:7], strict=True)
        ),
    )
    options = {
        "patch_size": 2,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 16, "longest_edge": 256},
    }
    processor = CohereCompassProcessor(
        tokenizer=tokenizer,
        image_processor=CohereCompassImageProcessor(**options),
        video_processor=CohereCompassVideoProcessor(**options),
    )
    processor.save_pretrained(source)
    prompts = []
    for h, w in ((8, 16), (12, 8)):
        prompts.append(
            processor(
                text=["read <|VISION_START|><|IMAGE_PAD|><|VISION_END|> here"],
                images=[torch.randint(0, 256, (3, h, w), dtype=torch.uint8)],
                return_tensors="pt",
            )
        )
    prompts.append(
        processor(
            text=["read <|VISION_START|><|VIDEO_PAD|><|VISION_END|> here"],
            videos=[torch.randint(0, 256, (4, 3, 8, 12), dtype=torch.uint8)],
            video_metadata=[{"fps": 2, "total_num_frames": 4, "frames_indices": [0, 1, 2, 3]}],
            do_sample_frames=False,
            return_tensors="pt",
        )
    )
    for i, prompt in enumerate(prompts):
        save_file(
            {k: v.contiguous() for k, v in prompt.items() if torch.is_tensor(v)}, path / f"prompt{i}.safetensors"
        )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_north_micro_packed_media(tmp_path, device):
    from tests.test_standalone_qwen2_vl import _compare_packed

    _source(tmp_path)
    _compare_packed(tmp_path, device)
