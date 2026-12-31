# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor-generated media and paged decoding against production packed Qwen VL."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_QWEN4_ALIASES = {"qwen4_dense": "qwen4", "qwen4dense": "qwen4", "qwen4moe": "qwen4_moe"}
_QWEN4_ROUTED = {"qwen4_moe", "qwen4_exp", "qwen4moe"}
_ROUTED = _QWEN4_ROUTED | {"qwen3_5_moe"}
_GLM_TIMESTAMPED = {"glm4v", "glm4v_moe"}
_GLM_VISION = {"glm_ocr"} | _GLM_TIMESTAMPED


def _save_model(model, dst, *, max_shard_size, save_original_format=None, state_dict=None):
    if hasattr(model, "save_pretrained"):
        kwargs = {"max_shard_size": max_shard_size}
        if save_original_format is not None:
            kwargs["save_original_format"] = save_original_format
        if state_dict is not None:
            kwargs["state_dict"] = state_dict
        model.save_pretrained(dst, **kwargs)
        return

    from gptqmodel.reshard import SaveConfig, ShardConfig

    kwargs = {"config": SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=max_shard_size))}
    if save_original_format is not None:
        kwargs["save_original_format"] = save_original_format
    if state_dict is not None:
        kwargs["state_dict"] = state_dict
    model.save(dst, **kwargs)


def _save_processor(processor, dst):
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(dst)
    else:
        processor.save(dst)


def _source(path, family, *, rope_theta=10000.0, include_mixed=False):
    if family == "exaone4_5":
        _exaone_source(path)
        return
    if family in _GLM_VISION:
        _glm_vision_source(path, family)
        return

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2_5_VLConfig,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2_5_VLProcessor,
        Qwen2VLConfig,
        Qwen2VLForConditionalGeneration,
        Qwen2VLImageProcessor,
        Qwen2VLProcessor,
        Qwen2VLVideoProcessor,
    )

    torch.manual_seed(525)
    newer = family == "qwen2_5_vl"
    config_cls, model_cls, processor_cls = (
        (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor)
        if newer
        else (Qwen2VLConfig, Qwen2VLForConditionalGeneration, Qwen2VLProcessor)
    )
    released_type = _QWEN4_ALIASES.get(family, family)
    fourth = released_type in {"qwen4", "qwen4_moe", "qwen4_exp"}
    hybrid = fourth or family.startswith("qwen3_5")
    third = hybrid or family in {"qwen3_vl", "qwen3_vl_moe"}
    if third:
        from transformers import (
            Qwen3VLConfig,
            Qwen3VLForConditionalGeneration,
            Qwen3VLProcessor,
            Qwen3VLVideoProcessor,
        )

        config_cls, model_cls, processor_cls = Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    if family == "qwen3_vl_moe":
        from transformers import Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration

        config_cls, model_cls = Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration
    if fourth:
        from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor as NativeQwen2VLImageProcessor,
        )
        from gptqmodel.models.ports.native.qwen3_vl.video_processing_qwen3_vl import (
            Qwen3VLVideoProcessor as NativeQwen3VLVideoProcessor,
        )
        from gptqmodel.models.ports.qwen4.processing_qwen4 import Qwen4VLProcessor
        from gptqmodel.models.ports.runtime import TokenizersBackend

        processor_cls = Qwen4VLProcessor
        if released_type == "qwen4":
            from gptqmodel.models.ports.qwen4 import Qwen4Config, Qwen4ForConditionalGeneration

            config_cls, model_cls = Qwen4Config, Qwen4ForConditionalGeneration
        elif released_type == "qwen4_exp":
            from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
            from gptqmodel.models.ports.native.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

            config_cls, model_cls = Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
        else:
            from gptqmodel.models.ports.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

            config_cls, model_cls = Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    elif hybrid:
        import transformers

        prefix = "Qwen3_5Moe" if family.endswith("_moe") else "Qwen3_5"
        config_cls = getattr(transformers, prefix + "Config")
        model_cls = getattr(transformers, prefix + "ForConditionalGeneration")
    vision = {
        "patch_size": 2,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "depth": 2,
        "num_heads": 4,
        "hidden_size": 32,
    }
    vision.update(
        {"window_size": 8, "out_hidden_size": 32, "intermediate_size": 64, "fullatt_block_indexes": [1]}
        if newer
        else {"embed_dim": 32, "mlp_ratio": 2}
    )
    if third:
        vision.update(
            out_hidden_size=32, intermediate_size=64, num_position_embeddings=36, deepstack_visual_indexes=[0, 1]
        )
    if hybrid:
        vision.pop("deepstack_visual_indexes")
    config = config_cls(
        vision_config=vision,
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            **({"head_dim": 16 if hybrid else 8} if third else {}),
            **(
                {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "mlp_only_layers": [1],
                    "tie_word_embeddings": True,
                }
                if family == "qwen3_vl_moe"
                else {}
            ),
            **(
                {
                    "layer_types": ["linear_attention", "full_attention"],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                }
                if hybrid
                else {}
            ),
            **(
                {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                }
                if family == "qwen3_5_moe" or family in _QWEN4_ROUTED
                else {}
            ),
            **(
                {
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 16,
                    "indexer_compress_ratio": 3,
                    "indexer_budget": 9,
                    "hc_count": 2,
                    "hc_lowrank": 8,
                }
                if fourth
                else {}
            ),
            **(
                {
                    "ple_layer_ids": [1],
                    "split_ngram_parts": 2,
                    "ngram_vocab_size_base": 31,
                    "ple_embed_dim": 16,
                    "heads_per_ngram": 2,
                    "make_ngram_vocab_size_divisible_by": 8,
                }
                if family in _QWEN4_ROUTED
                else {}
            ),
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 63 if fourth else None,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": rope_theta,
                "mrope_section": [1, 1, 2],
                **({"partial_rotary_factor": 0.5} if hybrid else {}),
            },
        },
        **({"tie_word_embeddings": True} if family == "qwen3_5" else {}),
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )
    model = model_cls(config).half().eval()
    if include_mixed and family in {"qwen2_vl", "qwen2_5_vl"}:
        # Keep attention from being nearly uniform in the first tiny layer so
        # its saved activation order distinguishes media and text positions.
        with torch.no_grad():
            attn = model.model.language_model.layers[0].self_attn
            attn.q_proj.weight.mul_(6)
            attn.k_proj.weight.mul_(6)
    if family.endswith("_moe") or family in _QWEN4_ROUTED:
        with torch.no_grad():
            router = "router" if family in _QWEN4_ROUTED else "gate"
            getattr(model.model.language_model.layers[0].mlp, router).weight.zero_()
    state = None
    if family in _QWEN4_ROUTED:
        with torch.no_grad():
            model.model.language_model.layers[0].ple.conv1d.weight.uniform_(-0.1, 0.1)
        state = model.state_dict()
        key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        for i, shard in enumerate(state.pop(key + ".weight").chunk(2)):
            state[f"{key}.shard_{i}.weight"] = shard.contiguous()
    _save_model(model, path / "source", max_shard_size="64KB", save_original_format=not newer, state_dict=state)
    if family in _QWEN4_ALIASES:
        config_path = path / "source/config.json"
        saved = json.loads(config_path.read_text())
        saved["model_type"] = family
        if released_type == "qwen4":
            saved["text_config"]["model_type"] = "qwen4_dense_text"
        config_path.write_text(json.dumps(saved))
    if family == "qwen4_exp" or (hybrid and not fourth):
        # These releases use the outer model type for the nested vision config.
        config_path = path / "source/config.json"
        saved = json.loads(config_path.read_text())
        saved["vision_config"]["model_type"] = family
        config_path.write_text(json.dumps(saved))
    if family == "qwen3_vl_moe":
        manifest = json.loads((path / "source/model.safetensors.index.json").read_text())["weight_map"]
        assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in manifest
        assert "model.language_model.layers.1.mlp.gate_proj.weight" in manifest
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "read": 2,
        "<|image_pad|>": 3,
        "<|video_pad|>": 4,
        "<|vision_start|>": 5,
        "<|vision_end|>": 6,
        "here": 7,
    }
    vocab.update({v: i for i, v in enumerate(("hello", "world", "The", "h", "e", "l", "o", "w", "r", "d"), 8)})
    vocab.update({str(i): i for i in range(len(vocab), 64)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    special_tokens = {
        "image_token": "<|image_pad|>",
        "video_token": "<|video_pad|>",
        "vision_start_token": "<|vision_start|>",
        "vision_end_token": "<|vision_end|>",
    }
    if fourth:
        tokenizer = TokenizersBackend(
            tokenizer_object=tok,
            pad_token="<pad>",
            unk_token="<unk>",
            extra_special_tokens=special_tokens,
        )
    else:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            pad_token="<pad>",
            unk_token="<unk>",
            extra_special_tokens=special_tokens,
        )
    kwargs = {
        "patch_size": 2,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 16, "longest_edge": 256},
    }
    processor = processor_cls(
        tokenizer=tokenizer,
        image_processor=(NativeQwen2VLImageProcessor if fourth else Qwen2VLImageProcessor)(**kwargs),
        video_processor=(
            NativeQwen3VLVideoProcessor
            if fourth
            else (Qwen3VLVideoProcessor if third else Qwen2VLVideoProcessor)
        )(**kwargs),
    )
    _save_processor(processor, path / "source")
    if fourth and family != "qwen4_exp":
        source = path / "source"
        compat = source / "tokenizer-compat"
        compat.mkdir()
        _save_processor(tokenizer, compat)
        (source / "tokenizer.json").unlink()
        (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))
    prompts = []
    for h, w in ((8, 16), (12, 8)):
        pixels = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
        prompts.append(
            processor(
                text=["read <|vision_start|><|image_pad|><|vision_end|> here"], images=[pixels], return_tensors="pt"
            )
        )
    prompts.append(
        processor(
            text=["read <|vision_start|><|video_pad|><|vision_end|> here"],
            videos=[torch.randint(0, 256, (4, 3, 8, 12), dtype=torch.uint8)],
            video_metadata=[{"fps": 4, "total_num_frames": 4, "frames_indices": [0, 1, 2, 3]}],
            do_sample_frames=False,
            return_tensors="pt",
        )
    )
    if third or include_mixed:
        # Two distinct images produce identical occupied positions and text IDs.
        alternate = torch.randint(0, 256, (3, 8, 16), dtype=torch.uint8)
        prompts.append(
            processor(
                text=["read <|vision_start|><|image_pad|><|vision_end|> here"], images=[alternate], return_tensors="pt"
            )
        )
        assert torch.equal(prompts[0]["input_ids"], prompts[-1]["input_ids"])
        prompts.append(
            processor(
                text=[
                    "read <|vision_start|><|video_pad|><|vision_end|> here <|vision_start|><|image_pad|><|vision_end|>"
                ],
                images=[alternate],
                videos=[torch.randint(0, 256, (4, 3, 8, 12), dtype=torch.uint8)],
                video_metadata=[{"fps": 4, "total_num_frames": 4, "frames_indices": [0, 1, 2, 3]}],
                do_sample_frames=False,
                return_tensors="pt",
            )
        )
    _save_prompt_baselines(path, model, prompts)
    return


def _exaone_source(path):
    from tests.test_exaone4_local_port import tiny_model, tiny_processor

    torch.manual_seed(438)
    model = tiny_model("exaone4_5").half().eval()
    _save_model(model, path / "source", max_shard_size="64KB")
    processor = tiny_processor()
    _save_processor(processor, path / "source")
    prompts = [
        processor(
            text=["t5 <|image_pad|> t9"],
            images=[torch.randint(0, 256, (3, h, w), dtype=torch.uint8)],
            return_tensors="pt",
        )
        for h, w in ((4, 16), (4, 16), (8, 8))
    ]
    assert torch.equal(prompts[0]["input_ids"], prompts[1]["input_ids"])
    prompts.append(processor(
        text=["t5 <|image_pad|> t9 <|video_pad|> t11"],
        images=[torch.randint(0, 256, (3, 4, 16), dtype=torch.uint8)],
        videos=[torch.randint(0, 256, (4, 3, 4, 8), dtype=torch.uint8)],
        return_tensors="pt",
    ))
    padded = dict(prompts[2])
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in padded:
            padded[key] = torch.nn.functional.pad(padded[key], (2, 0))
    prompts.append(padded)
    _save_prompt_baselines(path, model, prompts)


def _glm_vision_reference_classes(family):
    if family == "glm_ocr":
        from gptqmodel.models.ports.native.glm_ocr.configuration_glm_ocr import GlmOcrConfig
        from gptqmodel.models.ports.native.glm_ocr.modeling_glm_ocr import GlmOcrForConditionalGeneration

        return GlmOcrConfig, GlmOcrForConditionalGeneration

    if family == "glm4v_moe":
        from transformers import Glm4vMoeConfig, Glm4vMoeForConditionalGeneration

        return Glm4vMoeConfig, Glm4vMoeForConditionalGeneration

    from transformers import Glm4vConfig, Glm4vForConditionalGeneration

    return Glm4vConfig, Glm4vForConditionalGeneration


def _glm_vision_source(path, family):
    from gptqmodel.models.ports.native.glm46v.image_processing_glm46v import Glm46VImageProcessor
    from gptqmodel.models.ports.native.glm46v.processing_glm46v import Glm46VProcessor
    from gptqmodel.models.ports.native.glm46v.video_processing_glm46v import Glm46VVideoProcessor
    from tests.test_exaone4_local_port import tiny_tokenizer

    config_class, model_class = _glm_vision_reference_classes(family)
    ocr = family == "glm_ocr"
    moe = family == "glm4v_moe"
    torch.manual_seed(405)
    config = config_class(
        image_token_id=67,
        video_token_id=68,
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "vocab_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4 if ocr else 2, "num_key_value_heads": 2 if ocr else 1,
            **({"head_dim": 8} if ocr else {"attention_bias": True}),
            **({"head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 2, "first_k_dense_replace": 1,
                "moe_intermediate_size": 32, "n_shared_experts": 1, "n_group": 1, "topk_group": 1} if moe else {}),
            "rope_parameters": {"mrope_section": [2, 1, 1], "rope_type": "default", "rope_theta": 10000.0,
                                "partial_rotary_factor": 1.0 if ocr else 0.5},
        },
        vision_config={
            "hidden_size": 32, "out_hidden_size": 32, "intermediate_size": 64, "depth": 2,
            "num_heads": 4, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            **({} if ocr else {"image_size": 8}),
        },
    )
    if hasattr(model_class, "_from_config"):
        model = model_class._from_config(config, attn_implementation="eager").half().eval()
    else:
        config._attn_implementation = "eager"
        model = model_class(config).half().eval()
    if moe:
        model.set_experts_implementation("eager")
        router = model.model.language_model.layers[1].mlp.gate.float()
        with torch.no_grad():
            router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.35, -0.3, 0.05]))
    _save_model(model, path / "source", max_shard_size="64KB", save_original_format=not moe)
    source_config = path / "source/config.json"
    config_data = json.loads(source_config.read_text())
    text = config_data["text_config"]
    if ocr:
        assert not text.get("attention_bias", False)
        text["attention_bias"] = True
        assert config.text_config.__class__.from_dict(text).attention_bias is False
    else:
        config_data["auto_map"] = {"AutoModelForImageTextToText": "ownership_sentinel.Missing"}
        rope = text.pop("rope_parameters")
        for key in ("partial_rotary_factor", "rope_theta"):
            text[key] = rope.pop(key)
        text["rope_scaling"] = rope
        config_data["vision_config"]["model_type"] = family
    source_config.write_text(json.dumps(config_data))
    processor = Glm46VProcessor(
        tokenizer=tiny_tokenizer(),
        image_processor=Glm46VImageProcessor(),
        video_processor=Glm46VVideoProcessor(),
    )
    processor.save(path / "source")

    def prompt(image_grid, video_grid=None):
        tokens, types, inputs = [1, 5], [0, 0], {}
        for grid, token, grid_name, pixel_name in (
            (image_grid, 67, "image_grid_thw", "pixel_values"),
            (video_grid, 68, "video_grid_thw", "pixel_values_videos"),
        ):
            if grid is not None:
                shape = torch.tensor([grid])
                patches = shape.prod().item()
                frames = grid[0] if token == 68 and not ocr else 1
                count = patches // (4 * frames)
                for _ in range(frames):
                    tokens.extend([token if ocr else 67] * count + [6])
                    types.extend([token - 66] * count + [0])
                inputs.update({grid_name: shape, pixel_name: torch.randn(patches, 24)})
        ids = torch.tensor([tokens + [7]])
        media = torch.tensor([types + [0]], dtype=torch.int32)
        return dict(input_ids=ids, mm_token_type_ids=media, attention_mask=torch.ones_like(ids), **inputs)

    video_grid = (2, 4, 4) if ocr else (2, 2, 8)
    prompts = [prompt((1, 4, 8)), prompt((1, 2, 4) if ocr else None, video_grid), prompt((1, 4, 8))]
    assert torch.equal(prompts[0]["input_ids"], prompts[2]["input_ids"])
    if ocr:
        _save_prompt_baselines(path, model, prompts)
    else:
        prompts.append(prompt((1, 2, 4), (2, 4, 4)))
        _save_prompt_baselines(path, lambda **kwargs: _glm_video_reference_forward(model, **kwargs), prompts)


def _glm_video_reference_forward(model, *, use_cache, **prompt):
    if "image_grid_thw" not in prompt or "video_grid_thw" not in prompt:
        return model(**prompt, use_cache=use_cache)

    # HF GLM-4V treats either modality's placeholders as one token ID. For a
    # mixed prompt, project each stream independently and feed the oracle text
    # decoder the processor-selected embedding rows and three-axis positions.
    ids, types = (prompt[key] for key in ("input_ids", "mm_token_type_ids"))
    hidden = model.get_input_embeddings()(ids)
    hidden[types == 1] = torch.cat(model.model.get_image_features(
        prompt["pixel_values"], prompt["image_grid_thw"],
    ).pooler_output)
    hidden[types == 2] = torch.cat(model.model.get_video_features(
        prompt["pixel_values_videos"], prompt["video_grid_thw"],
    ).pooler_output)
    positions, _ = model.model.get_rope_index(
        ids, types, prompt["image_grid_thw"], prompt["video_grid_thw"], prompt["attention_mask"],
    )
    return model(inputs_embeds=hidden, position_ids=positions, attention_mask=prompt["attention_mask"], use_cache=use_cache)


def _glm_video_reference_tokens(model, prompt):
    if "image_grid_thw" not in prompt or "video_grid_thw" not in prompt:
        return model.generate(**prompt, max_new_tokens=4, do_sample=False, eos_token_id=None)[:, -4:]
    output = _glm_video_reference_forward(model, use_cache=True, **prompt)
    _, delta = model.model.get_rope_index(
        *(prompt[k] for k in ("input_ids", "mm_token_type_ids", "image_grid_thw", "video_grid_thw", "attention_mask")),
    )
    generated = []
    for _ in range(4):
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(token)
        output = model(input_ids=token, position_ids=output.cache.get_seq_length() + delta, cache=output.cache, use_cache=True)
    return torch.cat(generated, dim=1)


def _save_prompt_baselines(path, model, prompts):
    from safetensors.torch import save_file

    for i, prompt in enumerate(prompts):
        values = {k: v.contiguous() for k, v in prompt.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            baseline = model(**values, use_cache=False).logits
        save_file(values, path / f"prompt{i}.safetensors")
        save_file({"logits": baseline[:, values["attention_mask"][0].bool()].float()}, path / f"dense{i}.safetensors")


def _glm_unpacked_state(path, device):
    from safetensors.torch import load_file

    quant = json.loads((path / "config.json").read_text())["quantization_config"]
    state = load_file(path / "model.safetensors", device=device)
    awq = quant["quant_method"] == "awq"
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28] if awq else list(range(0, 32, 4)), device=device)

    def unpack(words):
        return ((words[..., None] >> shifts) & 15).flatten(-2)

    for key in tuple(state):
        if key.endswith(".qweight"):
            name = key.removesuffix(".qweight")
            weights = state.pop(key)
            scales = state.pop(name + ".scales")
            offsets = unpack(state.pop(name + ".qzeros"))
            if awq:
                groups = torch.arange(weights.size(0), device=device) // quant["group_size"]
                codes = unpack(weights)
            else:
                groups = state.pop(name + ".g_idx").long()
                codes = unpack(weights.T).T
            state[name + ".weight"] = ((codes - offsets[groups]) * scales[groups]).T.contiguous()
    return state


def _glm_fuse_reference_experts(state, count):
    for name in tuple(state):
        if name.endswith(".mlp.experts.0.gate.weight"):
            prefix = name.removesuffix("0.gate.weight")
            state[prefix + "gate_up_proj"] = torch.stack([
                torch.cat([state.pop(f"{prefix}{i}.{kind}.weight") for kind in ("gate", "up")])
                for i in range(count)
            ])
            state[prefix + "down_proj"] = torch.stack([state.pop(f"{prefix}{i}.down.weight") for i in range(count)])


def _glm_vision_packed_reference(path, device, family):
    config_class, model_class = _glm_vision_reference_classes(family)
    if hasattr(config_class, "from_pretrained"):
        config = config_class.from_pretrained(path / "source")
    else:
        from gptqmodel.models.auto import MODEL_MAP

        config = MODEL_MAP[family].loader.load_config(path / "source")
    state = _glm_unpacked_state(path / "packed", device)
    if family == "glm4v_moe":
        _glm_fuse_reference_experts(state, config.text_config.num_local_experts)
    else:
        # The native module declares a fused dense projection and the standalone
        # checkpoint stores separately packed operands for its two children.
        for i in range(config.text_config.num_hidden_layers):
            prefix = f"model.language_model.layers.{i}.mlp."
            state[prefix + "gate_up_proj.weight"] = torch.cat([
                state.pop(prefix + kind + ".weight") for kind in ("gate", "up")
            ])
    if hasattr(model_class, "_from_config"):
        model = model_class._from_config(config, attn_implementation="eager")
    else:
        config._attn_implementation = "eager"
        model = model_class(config)
    model = model.to(device, torch.float16)
    if family == "glm4v_moe":
        model.set_experts_implementation("eager")
        for layer in model.model.language_model.layers[config.text_config.first_k_dense_replace:]:
            layer.mlp.gate.float()
    from tests.test_standalone_llama import released_state_dict

    model.load_state_dict(released_state_dict(model, state), strict=True)
    return model.eval()


def _qwen_vl_calibration_rows(root):
    from safetensors.torch import load_file

    return [{"input_ids": torch.tensor([[1, 7, 8, 9]])},
            *(load_file(root / f"prompt{i}.safetensors") for i in (0, 2, 4))]


def _qwen_vl_calibration_projection(family):
    return "1.self_attn.out" if family.startswith("qwen3_5") else "0.mlp.down"


def _qwen_vl_group_order(model, rows, path, *, flatten_positions=False):
    observed = []
    projection = model.model.language_model.layers.get_submodule(path)
    with projection.register_forward_pre_hook(lambda module, args: observed.append(args[0].flatten(0, 1))):
        for row in rows:
            positions = {"position_ids": torch.arange(row["input_ids"].size(1))[None]} if flatten_positions else {}
            model(**row, **positions, use_cache=False)
    energy = torch.cat(observed).float().square().sum(0)
    order = energy.argsort(descending=True, stable=True)
    groups = torch.empty_like(order, dtype=torch.int32)
    groups[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
    return groups


@torch.inference_mode()
def _worker(mode, root, device):
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    family = json.loads((root / "source/config.json").read_text())["model_type"]
    calibrate = mode.startswith("calibrated-")
    mode = mode.removeprefix("calibrated-")
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        if not (root / "packed").exists():
            fmt = "gptq_v2" if family.endswith("_moe") or family in _QWEN4_ROUTED else "gemm"
            options = {}
            if calibrate:
                fmt = "gptq_v2"
                rows = _qwen_vl_calibration_rows(root)
                invalid = dict(rows[1])
                invalid.pop("image_grid_thw")
                with pytest.raises(ValueError, match="pixels and grid metadata together"):
                    quantize_checkpoint(root / "source", root / "packed", group_size=16,
                                        checkpoint_format=fmt, calibration_data=[invalid])
                assert not (root / "packed").exists()
                options.update(calibration_data=[rows[0]["input_ids"], *rows[1:]], desc_act=True)
            quantize_checkpoint(root / "source", root / "packed", group_size=16, checkpoint_format=fmt, **options)
            if family in _QWEN4_ROUTED:
                from safetensors import safe_open

                with safe_open(root / "packed/model.safetensors", framework="pt") as archive:
                    assert any(key.endswith(".ngram_embedding.weight") for key in archive.keys())
                if family != "qwen4_exp":
                    assert (root / "packed/tokenizer-compat/tokenizer.json").is_file()
        model = load_checkpoint(root / "packed", dtype=torch.float16, device=device)
    elif family in _GLM_VISION:
        model = _glm_vision_packed_reference(root, device, family)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
        ).model.eval()
        if calibrate and device == "cpu":
            rows = _qwen_vl_calibration_rows(root)
            path = _qwen_vl_calibration_projection(family)
            expected = _qwen_vl_group_order(model, rows, path)
            flat = _qwen_vl_group_order(model, rows, path, flatten_positions=True)
            assert not expected.equal(flat)
            group_map = load_file(root / "packed/model.safetensors")[f"model.language_model.layers.{path}.g_idx"]
            assert group_map.equal(expected)
    prompts = [load_file(path, device=device) for path in sorted(root.glob("prompt*.safetensors"))]
    results = {}
    for i, prompt in enumerate(prompts):
        video = "pixel_values_videos" in prompt
        pixels, grid = (
            (prompt["pixel_values_videos"], prompt["video_grid_thw"])
            if video
            else (prompt["pixel_values"], prompt["image_grid_thw"])
        )
        if family in {"qwen3_vl", "qwen3_vl_moe"}:
            if mode == "standalone":
                _, levels = model.model.visual(pixels, grid)
            else:
                levels = model.model.visual(pixels, grid_thw=grid).deepstack_features
            assert len(levels) == 2
            for level, features in enumerate(levels):
                results[f"deepstack{i}.{level}"] = features.float().cpu().contiguous()
        if mode == "standalone":
            features = model.get_video_features(pixels, grid) if video else model.get_image_features(pixels, grid)
        else:
            method = model.model.get_video_features if video else model.model.get_image_features
            features = torch.cat(method(pixels, grid).pooler_output)
        if family != "exaone4_5":
            if mode == "standalone":
                positions, delta = model._positions(
                    prompt["input_ids"],
                    prompt["mm_token_type_ids"],
                    prompt["attention_mask"],
                    prompt.get("image_grid_thw"),
                    prompt.get("video_grid_thw"),
                    prompt.get("second_per_grid_ts"),
                )
            else:
                positions, delta = model.model.get_rope_index(
                    input_ids=prompt["input_ids"],
                    mm_token_type_ids=prompt["mm_token_type_ids"],
                    attention_mask=prompt["attention_mask"],
                    image_grid_thw=prompt.get("image_grid_thw"),
                    video_grid_thw=prompt.get("video_grid_thw"),
                    second_per_grid_ts=prompt.get("second_per_grid_ts"),
                )
            results[f"positions{i}"] = positions
            results[f"delta{i}"] = delta
        results[f"features{i}"] = features.float()
        glm_video_reference = mode == "reference" and family in _GLM_TIMESTAMPED
        mixed_glm_reference = glm_video_reference and video and "image_grid_thw" in prompt
        output = _glm_video_reference_forward(model, **prompt, use_cache=True) if glm_video_reference else model(**prompt, use_cache=True)
        mask = prompt["attention_mask"]
        results[f"prefill{i}"] = output.logits[:, mask[0].bool()].float()
        continuation_mask = {} if mask.all() else {"attention_mask": torch.nn.functional.pad(mask, (0, 1), value=1)}
        if mixed_glm_reference:
            continuation_mask["position_ids"] = output.cache.get_seq_length() + results[f"delta{i}"]
        results[f"decode{i}"] = model(
            input_ids=torch.tensor([[7]], device=device), cache=output.cache, use_cache=True, **continuation_mask,
        ).logits.float()
    if mode == "standalone":
        if family != "exaone4_5":
            assert results["delta0"].item() != results["delta1"].item()
        first = model(**prompts[0], use_cache=True)
        model(**prompts[1], use_cache=True)
        continued = model(input_ids=torch.tensor([[7]], device=device), cache=first.cache, use_cache=True)
        torch.testing.assert_close(continued.logits.float(), results["decode0"], atol=0, rtol=0)
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        events = {i: [] for i in range(len(prompts))}
        for i, p in enumerate(prompts):
            engine.submit(i, p["input_ids"][0].tolist(), processor_inputs=p, max_new_tokens=4)
            for rid, t, _ in engine.step():
                events[rid].append(t)
        while len(events[len(prompts) - 1]) < 4:
            for rid, t, _ in engine.step():
                events[rid].append(t)
        results["tokens"] = torch.tensor(list(events.values()))
    elif family in _GLM_TIMESTAMPED:
        results["tokens"] = torch.cat([_glm_video_reference_tokens(model, prompt) for prompt in prompts])
    else:
        results["tokens"] = torch.cat(
            [model.generate(**p, max_new_tokens=4, do_sample=False, eos_token_id=None)[:, -4:] for p in prompts]
        )
    save_file({k: v.cpu().contiguous() for k, v in results.items()}, root / f"{mode}.safetensors")


@pytest.mark.parametrize(
    "family",
    ["exaone4_5", "glm_ocr", "glm4v", "glm4v_moe", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe", "qwen4_exp",
     *_QWEN4_ALIASES],
)
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_packed_vl_processor_and_interleaved_decode(tmp_path, family, device):
    _source(tmp_path, family)
    _compare_packed(tmp_path, device)


@pytest.mark.parametrize("family", ["qwen2_vl", "qwen2_5_vl", "qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]
)
def test_calibrated_qwen_vl_media_and_interleaved_decode(tmp_path, family, device):
    from safetensors.torch import load_file

    _source(tmp_path, family, rope_theta=16.0, include_mixed=True)
    _compare_packed(tmp_path, device, calibrate=True)
    raw_source = {}
    for file in (tmp_path / "source").glob("model*.safetensors"):
        for name, value in load_file(file).items():
            if name.startswith("visual."):
                # Published Qwen2-VL puts the vision tower at the checkpoint root.
                name = f"model.{name}"
            if name.startswith("model.visual."):
                raw_source[name] = value
    packed = load_file(tmp_path / "packed/model.safetensors")
    packed_visual = {name for name in packed if name.startswith("model.visual.")}
    # The packed checkpoint is canonical where the runtime renamed a container,
    # attention projection or norm (`attn.qkv`, `norm1`, ...). Leaves the
    # standalone vision tower still registers keep their released spelling
    # (`mlp.fc1`/`fc2`), so only accept a canonical name that actually exists.
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    source = {}
    for name, value in raw_source.items():
        canonical = canonicalize_checkpoint_key(name)
        source[canonical if canonical in packed_visual else name] = value
    assert source and source.keys() == {name for name in packed if name.startswith("model.visual.")}
    for name, value in source.items():
        assert packed[name].dtype == value.dtype
        assert packed[name].equal(value)
    path = _qwen_vl_calibration_projection(family)
    group_map = packed[f"model.language_model.layers.{path}.g_idx"]
    assert not group_map.equal(torch.arange(group_map.numel(), dtype=group_map.dtype) // 16)


@pytest.mark.parametrize("family, counts, digest", [
    ("glm4v", (744, 280), "1d235f02773e46d3d7ece7bed77a60e34ec1609b5ad2da69b74a37c93a813e61"),
    ("glm4v_moe", (18106, 17602), "6f2796dac0b50fbb2ab4668da824a2ed72b1181871ef3b4118569c655d0ae9cc"),
])
def test_glm4v_released_projection_inventory(family, counts, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": family,
        "architectures": ["Glm4vMoeForConditionalGeneration" if family.endswith("_moe") else "Glm4vForConditionalGeneration"],
        "image_token_id": 151363,
        "video_token_id": 151364,
        "text_config": {
            "model_type": family + "_text",
            "rope_parameters": {"rope_theta": 500000, "partial_rotary_factor": 0.5, "mrope_section": [8, 12, 12]},
        },
        "vision_config": {"model_type": family + "_vision"},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    fingerprint = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (len(shapes), len(projections)) == counts
    assert fingerprint == digest


@pytest.mark.parametrize("checkpoint_format", ("gemm", "gptq_v2"))
@torch.inference_mode()
def test_glm4v_moe_headless_checkpoint_and_cache(tmp_path, checkpoint_format):
    from safetensors.torch import load_file, save_file
    from transformers import Glm4vMoeTextConfig, Glm4vMoeTextModel

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    _glm_vision_source(tmp_path, "glm4v_moe")
    source = tmp_path / "source"
    headless = tmp_path / "headless"
    packed = tmp_path / "headless-packed"
    headless.mkdir()
    config = json.loads((source / "config.json").read_text())["text_config"]
    config.update(model_type="glm4v_moe_text", architectures=["Glm4vMoeTextModel"])
    (headless / "config.json").write_text(json.dumps(config))
    prefix = "model.language_model."
    tensors = {
        key.removeprefix(prefix): tensor
        for shard in source.glob("model*.safetensors")
        for key, tensor in load_file(shard).items()
        if key.startswith(prefix)
    }
    assert "layers.1.mlp.experts.gate_up_proj" in tensors
    save_file(tensors, headless / "model.safetensors")
    quantize_checkpoint(headless, packed, group_size=16, checkpoint_format=checkpoint_format)
    model = load_checkpoint(packed, dtype=torch.float16, device="cpu")
    assert model.layers[1].mlp.router.weight.dtype == torch.float32
    torch.testing.assert_close(
        model.layers[1].mlp.router.e_score_correction_bias, tensors["layers.1.mlp.gate.e_score_correction_bias"],
        atol=0, rtol=0,
    )
    assert "lm_head.weight" not in model.state_dict()
    with pytest.raises(NotImplementedError, match="trained LM head"):
        model.continuous_dispatch()
    reference = Glm4vMoeTextModel._from_config(Glm4vMoeTextConfig.from_dict(config), attn_implementation="eager").half().eval()
    reference.set_experts_implementation("eager")
    reference.layers[1].mlp.gate.float()
    state = _glm_unpacked_state(packed, "cpu")
    _glm_fuse_reference_experts(state, reference.config.num_local_experts)
    from tests.test_standalone_llama import released_state_dict

    reference.load_state_dict(released_state_dict(reference, state), strict=True)
    tokens = torch.tensor([[1, 11, 12, 6, 23, 5]])
    positions = torch.tensor([[[0, 1, 2, 2, 4, 5]], [[0, 1, 2, 3, 4, 5]], [[0, 1, 3, 3, 4, 5]]])
    expected = reference(tokens, position_ids=positions, use_cache=False).last_hidden_state
    prefill = model(tokens[:, :4], position_ids=positions[..., :4], use_cache=True)
    suffix = model(tokens[:, 4:], position_ids=positions[..., 4:], cache=prefill.cache, use_cache=True)
    assert suffix.cache.get_seq_length() == tokens.size(1)
    torch.testing.assert_close(torch.cat((prefill.last_hidden_state, suffix.last_hidden_state), dim=1), expected,
                               atol=0.003, rtol=0.004)


def test_qwen3_5_preserves_auxiliary_mtp(tmp_path):
    from safetensors.torch import load_file, save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    _source(tmp_path, "qwen3_5")
    source = tmp_path / "source"
    manifest = source / "model.safetensors.index.json"
    index = json.loads(manifest.read_text())
    name = "mtp.fc.weight"
    tensor = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    save_file({name: tensor}, source / "mtp.safetensors")
    index["weight_map"][name] = "mtp.safetensors"
    index["metadata"]["total_size"] += tensor.numel() * tensor.element_size()
    manifest.write_text(json.dumps(index))
    dest = tmp_path / "packed"
    quantize_checkpoint(source, dest, group_size=16, checkpoint_format="gemm")
    stored = next(weights[name] for file in dest.glob("*.safetensors") if name in (weights := load_file(file)))
    torch.testing.assert_close(stored, tensor, atol=0, rtol=0)
    model = load_checkpoint(dest)
    assert name not in model.state_dict()


def _compare_packed(tmp_path, device, *, calibrate=False):
    from safetensors.torch import load_file

    for mode in ("standalone", "reference"):
        worker = f"calibrated-{mode}" if calibrate else mode
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_qwen2_vl", worker, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    got, want = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    family = json.loads((tmp_path / "source/config.json").read_text())["model_type"]
    if family == "exaone4_5":
        assert not torch.allclose(got["prefill0"], got["prefill1"], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(got["tokens"][2], got["tokens"][4], atol=0, rtol=0)
        torch.testing.assert_close(got["decode2"], got["decode4"], atol=0.0015, rtol=0.004)
    if family in _GLM_VISION:
        assert not torch.allclose(got["prefill0"], got["prefill2"], atol=1e-3, rtol=1e-3)
    routed_cuda = family in _ROUTED and device == "cuda"
    for k in got:
        if routed_cuda and k.startswith("prefill"):
            # A near-tie at an intermediate sparse routing boundary can select
            # another expert or index group with fp16 fused attention.
            assert (got[k] - want[k]).square().mean().sqrt() < 0.0004
            torch.testing.assert_close(got[k], want[k], atol=0.004, rtol=0.004)
            torch.testing.assert_close(got[k][:, -1], want[k][:, -1], atol=0.0015, rtol=0.004)
            continue
        if routed_cuda and k.startswith("decode"):
            # A decode step has a single position, so one expert flip moves
            # every logit in the tensor at once. Keep the argmax exact and
            # allow the near-tie spread.
            assert (got[k] - want[k]).square().mean().sqrt() < 0.0025
            torch.testing.assert_close(got[k], want[k], atol=0.008, rtol=0.004)
            torch.testing.assert_close(got[k].argmax(-1), want[k].argmax(-1))
            continue
        torch.testing.assert_close(
            got[k], want[k], atol=0 if k == "tokens" else 0.0015, rtol=0 if k == "tokens" else 0.004
        )
    # The GLM-4V fixture's independent unpacked AWQ oracle has an RMSE of
    # 0.0251 against its dense source. The tighter packed parity gate is above.
    dense_rmse_limit = 0.027 if family == "glm4v" else 0.025
    for i in range(len(list(tmp_path.glob("dense*.safetensors")))):
        dense = load_file(tmp_path / f"dense{i}.safetensors")["logits"]
        assert (got[f"prefill{i}"] - dense).square().mean().sqrt() < dense_rmse_limit


@pytest.fixture(scope="module", params=["exaone4_5", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe", "qwen4_exp"])
def production_qwen3_vl(tmp_path_factory, request):
    from safetensors import safe_open

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel
    from gptqmodel.quantization import AWQConfig

    root = tmp_path_factory.mktemp("production_qwen3_vl")
    _source(root, request.param)
    quant = AWQConfig(bits=4, group_size=16, sym=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None)
    model = GPTQModel.load(
        str(root / "source"),
        quantization=quant,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    rows = torch.randint(8, 63, (4, 32), generator=torch.Generator().manual_seed(929))
    calibration = [{"input_ids": row[None], "attention_mask": torch.ones_like(row[None])} for row in rows]
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.AWQ_TORCH)
    model.save(str(root / "packed"))
    keys = set()
    for file in (root / "packed").glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            keys.update(f.keys())
    assert any(k.endswith(".self_attn.q.qweight") for k in keys)
    assert any("deepstack_merger_list" in k for k in keys) == (request.param in {"qwen3_vl", "qwen3_vl_moe"})
    if request.param.startswith("qwen3_5"):
        assert any(k.endswith(".linear_attn.in_proj_qkv.qweight") for k in keys)
    if request.param.endswith("_moe") or request.param in _QWEN4_ROUTED:
        assert any(".mlp.experts." in k and k.endswith(".qweight") for k in keys)
        assert "model.language_model.layers.0.mlp.router.weight" in keys
    if request.param == "qwen3_5_moe":
        assert any(k.endswith(".mlp.shared_expert.gate.qweight") for k in keys)
    if request.param == "qwen3_vl_moe":
        assert "model.language_model.layers.1.mlp.gate.weight" in keys
    return root


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_production_qwen3_vl_multimodal_decode(production_qwen3_vl, device, tmp_path):
    # Subprocesses write results privately when shards and processor inputs are shared.
    for entry in production_qwen3_vl.iterdir():
        (tmp_path / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    _compare_packed(tmp_path, device)


def test_qwen3_vl_moe_layer_partial_factories_are_unbound():
    from torch import nn

    from gptqmodel_torch.mixtral import SparseExpertMLP
    from gptqmodel_torch.qwen3_vl import _MoeLayer, _MoeText

    assert isinstance(_MoeLayer.__dict__["dense_mlp_class"], staticmethod)
    assert isinstance(_MoeLayer.__dict__["sparse_mlp_class"], staticmethod)

    config = {
        "model_type": "qwen3_moe",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [1],
        "norm_topk_prob": True,
        "rope_parameters": {"mrope_section": [1, 1, 2], "rope_theta": 10000.0},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 16, "version": "gemm"},
    }
    text = _MoeText(config)
    assert isinstance(text.model.layers[0].mlp, SparseExpertMLP)
    assert text.model.layers[0].mlp.stable_routing is False
    assert isinstance(text.model.layers[1].mlp.gate, nn.Linear)


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
