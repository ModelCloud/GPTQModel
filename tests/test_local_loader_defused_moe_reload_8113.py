# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from safetensors.torch import load_file, save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.local import _local_class
from gptqmodel.models.ports.aria_text import AriaTextConfig
from gptqmodel.models.ports.hy_v4 import HYV4Config
from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig


def _kimi_k25_config():
    cfg_cls = _local_class(MODEL_MAP["kimi_k25"].loader.config_class)
    cfg = cfg_cls(
        text_config={
            "model_type": "kimi_k2",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "first_k_dense_replace": 1,
            "kv_lora_rank": 8,
            "q_lora_rank": 8,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 8,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "routed_scaling_factor": 2.827,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
            "pos_emb_time": 4,
            "merge_kernel_size": [2, 2],
        },
        projection_hidden_size=16,
        image_token_id=30,
        video_token_id=31,
        vision_start_token_id=28,
        vision_end_token_id=29,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg._attn_implementation = "eager"
    return cfg


def _assert_defused_roundtrip(tmp_path, model_key, config):
    qmodel = MODEL_MAP[model_key]
    torch.manual_seed(8113)
    raw_dir = tmp_path / f"{model_key}_raw"
    defused_dir = tmp_path / f"{model_key}_defused"

    reference = qmodel.loader.from_config(config).eval()
    reference.save_pretrained(raw_dir, safe_serialization=True)

    # Control: raw fused checkpoint loads cleanly.
    model, raw_info = qmodel.loader.from_pretrained(
        str(raw_dir), output_loading_info=True, attn_implementation="eager"
    )
    assert not raw_info["missing_keys"]
    assert not raw_info["unexpected_keys"]

    # Defuse to per-expert canonical gate/up/down linears and save.
    assert _convert_model_with_defuser(qmodel, model, cleanup_original=True)
    model.eval()
    model.save_pretrained(defused_dir, safe_serialization=True)

    # Reload defused checkpoint through LocalModelLoader.from_pretrained.
    reloaded, defused_info = qmodel.loader.from_pretrained(
        str(defused_dir), output_loading_info=True, attn_implementation="eager"
    )
    reloaded.eval()
    assert not defused_info["missing_keys"]
    assert not defused_info["unexpected_keys"]

    input_ids = torch.tensor([[1, 5, 7, 9, 2]])
    with torch.no_grad():
        saved_logits = model(input_ids=input_ids).logits
        reloaded_logits = reloaded(input_ids=input_ids).logits
    assert torch.allclose(saved_logits, reloaded_logits, atol=1e-5, rtol=1e-5), (
        f"{model_key} max diff={(saved_logits - reloaded_logits).abs().max().item()}"
    )
    return model, reloaded, defused_dir


def test_kimi_k25_defused_checkpoint_reloads_via_local_loader(tmp_path):
    model, reloaded, defused_dir = _assert_defused_roundtrip(
        tmp_path, "kimi_k25", _kimi_k25_config()
    )
    saved_experts = model.model.language_model.layers[1].mlp.experts
    reloaded_experts = reloaded.model.language_model.layers[1].mlp.experts
    for idx in range(4):
        expected_gate_up = torch.cat(
            [saved_experts[str(idx)].gate.weight, saved_experts[str(idx)].up.weight],
            dim=0,
        )
        assert torch.equal(reloaded_experts.gate_up_proj[idx], expected_gate_up)
        assert torch.equal(
            reloaded_experts.down_proj[idx], saved_experts[str(idx)].down.weight
        )

    # Incomplete split checkpoint (missing expert 3) must not silently fill zeros.
    incomplete_dir = tmp_path / "kimi_k25_incomplete"
    incomplete_dir.mkdir()
    for path in defused_dir.iterdir():
        if path.suffix == ".safetensors":
            tensors = {
                k: v
                for k, v in load_file(str(path)).items()
                if ".experts.3." not in k
            }
            save_file(tensors, str(incomplete_dir / path.name))
        else:
            (incomplete_dir / path.name).write_bytes(path.read_bytes())

    _, incomplete_info = MODEL_MAP["kimi_k25"].loader.from_pretrained(
        str(incomplete_dir), output_loading_info=True, attn_implementation="eager"
    )
    assert "model.language_model.layers.1.mlp.experts.gate_up_proj" in incomplete_info["missing_keys"]
    assert "model.language_model.layers.1.mlp.experts.down_proj" in incomplete_info["missing_keys"]


def test_qwen3_moe_defused_checkpoint_reloads_via_local_loader(tmp_path):
    cfg = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    _assert_defused_roundtrip(tmp_path, "qwen3_moe", cfg)


def test_aria_text_transposed_defused_checkpoint_reloads_via_local_loader(tmp_path):
    cfg = AriaTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        moe_num_experts=4,
        moe_topk=2,
        moe_num_shared_experts=1,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    _assert_defused_roundtrip(tmp_path, "aria_text", cfg)


def test_gpt_oss_transposed_biased_defused_checkpoint_reloads_via_local_loader(tmp_path):
    cfg = GptOssConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    _assert_defused_roundtrip(tmp_path, "gpt_oss", cfg)


def test_hy_v4_defused_checkpoint_reloads_via_local_loader(tmp_path):
    cfg = HYV4Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=3,
        indexer_types=["full", "shared"],
        mlp_layer_types=["dense", "sparse"],
        intermediate_size=48,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        hc_mult=2,
        vocab_size=48,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attn_implementation="eager",
    )
    model, reloaded, defused_dir = _assert_defused_roundtrip(tmp_path, "hy_v4", cfg)
    saved_experts = model.model.layers[1].mlp.experts

    def assert_fused_experts(candidate):
        candidate_experts = candidate.model.layers[1].mlp.experts
        for index in range(4):
            expected_gate_up = torch.cat(
                [
                    saved_experts.get_submodule(f"{index}.gate").weight,
                    saved_experts.get_submodule(f"{index}.up").weight,
                ],
                dim=0,
            )
            assert torch.equal(candidate_experts.gate_up_proj[index], expected_gate_up)
            assert torch.equal(
                candidate_experts.down_proj[index],
                saved_experts.get_submodule(f"{index}.down").weight,
            )

    assert_fused_experts(reloaded)

    nested_root = tmp_path / "hy_v4_nested"
    nested_dir = nested_root / "checkpoint"
    nested_dir.mkdir(parents=True)
    for path in defused_dir.iterdir():
        (nested_dir / path.name).write_bytes(path.read_bytes())
    nested, nested_info = MODEL_MAP["hy_v4"].loader.from_pretrained(
        str(nested_root),
        subfolder="checkpoint",
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(nested_info.values()), nested_info
    assert_fused_experts(nested)

    incomplete_dir = tmp_path / "hy_v4_incomplete"
    incomplete_dir.mkdir()
    for path in nested_dir.iterdir():
        if path.suffix == ".safetensors":
            tensors = {
                key: value
                for key, value in load_file(str(path)).items()
                if ".mlp.experts.3." not in key
            }
            save_file(tensors, str(incomplete_dir / path.name))
        else:
            (incomplete_dir / path.name).write_bytes(path.read_bytes())

    _, incomplete_info = MODEL_MAP["hy_v4"].loader.from_pretrained(
        str(incomplete_dir), output_loading_info=True, attn_implementation="eager"
    )
    assert "model.layers.1.mlp.experts.gate_up_proj" in incomplete_info["missing_keys"]
    assert "model.layers.1.mlp.experts.down_proj" in incomplete_info["missing_keys"]
