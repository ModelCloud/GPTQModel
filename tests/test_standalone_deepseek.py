# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeepSeek MLA against the production loaders."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.test_standalone_llama import _block_model_dependencies
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["deepseek_v2", "deepseek_v3", "kimi_k2", "sarvam_mla", "axk1"])
def packed(request, tmp_path_factory):
    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
    from gptqmodel.models.ports.deepseek_v2.modeling_deepseek_v2 import DeepseekV2ForCausalLM
    from gptqmodel.models.ports.deepseek_v3 import DeepseekV3Config, DeepseekV3ForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    family = request.param
    v2 = family == "deepseek_v2"
    kimi = family == "kimi_k2"
    sarvam = family == "sarvam_mla"
    path = tmp_path_factory.mktemp(family)
    config_class = DeepseekV2Config if v2 else DeepseekV3Config
    model_class = DeepseekV2ForCausalLM if v2 else DeepseekV3ForCausalLM
    if family == "axk1":
        from gptqmodel.models.ports.decoder_variants.configuration import AXK1Config
        from gptqmodel.models.ports.decoder_variants.modeling import AXK1ForCausalLM

        config_class, model_class = AXK1Config, AXK1ForCausalLM
    cfg = config_class(
        vocab_size=512 if kimi else 96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        first_k_dense_replace=1,
        kv_lora_rank=32,
        q_lora_rank=None if v2 or sarvam else 32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        n_group=1 if sarvam else 2,
        topk_group=2 if kimi else 1,
        num_experts_per_tok=2,
        topk_method="group_limited_greedy" if v2 else "noaux_tc",
        norm_topk_prob=True,
        routed_scaling_factor=1.7,
        max_position_embeddings=128,
        bos_token_id=256 if kimi else 1,
        eos_token_id=257 if kimi else 2,
        pad_token_id=258 if kimi else 0,
        rope_interleave=not kimi,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 16,
            "rope_theta": 10000.0,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
        }
        if not kimi
        else {
            "rope_type": "yarn",
            "rope_theta": 50000.0,
            "factor": 32.0,
            "original_max_position_embeddings": 4,
            "beta_fast": 1.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )
    torch.manual_seed(321)
    model = model_class(cfg)
    if not v2:
        model.model.layers[1].mlp.router.e_score_correction_bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    source = path / "source"
    if family == "axk1":
        # Reproduce the published stacked banks, per-block norm and absent router offset.
        weights = {
            key.replace(".mlp.post_mlp_layernorm.", ".post_mlp_layernorm."): tensor
            for key, tensor in model.state_dict().items()
            if not key.endswith("e_score_correction_bias")
        }
        weights["model.layers.1.post_mlp_layernorm.weight"] = torch.linspace(0.7, 1.4, cfg.hidden_size)
        weights["model.layers.0.post_mlp_layernorm.weight"] = torch.zeros(cfg.hidden_size)
        model.save(source, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")), save_original_format=False)
    else:
        model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    assert (source / "model.safetensors.index.json").exists()
    if kimi:
        file = source / "config.json"
        config = json.loads(file.read_text())
        file.write_text(json.dumps(dict(config, model_type=family)))
        from tokenizers import AddedToken

        from gptqmodel.models.ports.deepseek_v3.tokenization_kimi import TikTokenTokenizer

        ranks = source / "tiktoken.model"
        ranks.write_text("".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)))
        special = {
            256 + i: AddedToken(token, special=True) for i, token in enumerate(["[BOS]", "[EOS]", "[PAD]", "[UNK]"])
        }
        TikTokenTokenizer(
            str(ranks),
            pad_token="[PAD]",
            unk_token="[UNK]",
            added_tokens_decoder=special,
            additional_special_tokens=[],
        ).save(source)
    else:
        if sarvam:
            file = source / "config.json"
            config = json.loads(file.read_text())
            scaling = config.pop("rope_parameters")
            scaling.pop("rope_type")
            config.update(
                model_type=family, architectures=["SarvamMLAForCausalLM"],
                num_experts=config.pop("n_routed_experts"), num_shared_experts=config.pop("n_shared_experts"),
                rope_scaling={**scaling, "type": "deepseek_yarn"}, head_dim=576, use_qk_norm=True,
            )
            for name in ("q_lora_rank", "n_group", "topk_group", "first_k_dense_replace", "num_nextn_predict_layers", "num_mtp_layers"):
                config.pop(name, None)
            file.write_text(json.dumps(config))
        save_tokenizer(source)
    output = path / "packed"
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_deepseek", str(source), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=90,
    )
    assert (output / "model.safetensors.index.json").exists()
    return output, 26 if v2 or sarvam else 28


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_packed_mla(packed, tmp_path, device):
    path, count = packed
    check_packed_moe(path, tmp_path, device, count)


@torch.inference_mode()
def test_latent_cache_payload(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    path, _ = packed
    standalone = load_checkpoint(path, dtype=torch.float16)
    production = GPTQModel.load(
        str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[1, 14, 7, 20], [2, 4, 19, 12]])
    cache = production_cache = None
    for tokens in ids.split([3, 1], dim=1):
        actual = standalone(tokens, cache=cache, use_cache=True)
        oracle = production(tokens, cache=production_cache, use_cache=True)
        cache, production_cache = actual.cache, oracle.cache
        torch.testing.assert_close(actual.logits, oracle.logits, atol=1e-3, rtol=2e-3)
        for layer, (latent, position_key) in cache.layers.items():
            length = cache.get_seq_length()
            assert latent.shape == (2, 1, length, 32)
            assert position_key.shape == (2, 1, length, 8)
            torch.testing.assert_close(latent, production_cache.layers[layer].keys, atol=3e-3, rtol=3e-3)
            torch.testing.assert_close(position_key, production_cache.layers[layer].values, atol=1e-3, rtol=2e-3)


@pytest.mark.parametrize("extra", [
    {"num_experts": 128, "n_routed_experts": 32},
    {"num_mtp_layers": 1},
    {"moe_router_enable_expert_bias": False},
])
def test_sarvam_mla_rejects_incompatible_metadata(extra):
    from gptqmodel_torch.deepseek import StandaloneSarvamMLA

    with pytest.raises(ValueError, match="Sarvam MLA"):
        StandaloneSarvamMLA({"model_type": "sarvam_mla", **extra})


def test_auxiliary_mtp_checkpoint_boundaries():
    from gptqmodel_torch.checkpoint import CheckpointIndexView
    from gptqmodel_torch.deepseek import StandaloneDeepseekV3

    config = {
        "model_type": "deepseek_v3",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "vocab_size": 96,
        "first_k_dense_replace": 1,
        "kv_lora_rank": 32,
        "q_lora_rank": None,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
        "num_nextn_predict_layers": 1,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    model = StandaloneDeepseekV3(config)
    index = CheckpointIndexView({f"model.layers.{i}.probe": object() for i in range(3)})
    assert set(model.normalize_checkpoint_index(index).keys()) == {"model.layers.0.probe", "model.layers.2.probe"}


def test_kimi_partial_groups_rejected():
    from gptqmodel_torch.deepseek import StandaloneKimiK2

    with pytest.raises(ValueError, match="Kimi-K2 requires"):
        StandaloneKimiK2({"model_type": "kimi_k2", "n_group": 2, "topk_group": 1})


if __name__ == "__main__":
    _block_model_dependencies()
    from gptqmodel_torch import checkpoint

    checkpoint._SHARD_BYTES = 16 * 1024
    checkpoint.quantize_checkpoint(Path(sys.argv[1]), Path(sys.argv[2]), group_size=32)
