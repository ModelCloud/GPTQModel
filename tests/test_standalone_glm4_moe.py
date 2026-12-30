# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=[
    pytest.param((family, mode), id=f"{family}-{mode}")
    for family in ("glm4_moe", "sarvam_moe", "param2moe")
    for mode in ("convert", "convert_gptq_v2", "calibrate_gptq_v2")
    if family == "param2moe" or mode != "calibrate_gptq_v2"
])
def packed(request, tmp_path_factory):
    family, mode = request.param
    root = tmp_path_factory.mktemp(family)
    norm = mode == "convert" or family == "param2moe"
    fused_layout = family != "glm4_moe"
    # Use the reference model's own config ABI and select its family-specific exporter.
    config_class = type("ExportConfig", (Glm4MoeConfig,), {"model_type": family}) if fused_layout else Glm4MoeConfig
    cfg = config_class(
        tie_word_embeddings=family == "param2moe", vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        attention_bias=True, use_qk_norm=norm, rms_norm_eps=1e-5,
        n_routed_experts=4, n_group=2, topk_group=1, num_experts_per_tok=2,
        first_k_dense_replace=1, n_shared_experts=1, moe_intermediate_size=32,
        routed_scaling_factor=2.5, norm_topk_prob=norm, num_nextn_predict_layers=1,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 1.0 if fused_layout else 0.5},
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(113)
    model = Glm4MoeForCausalLM(cfg).half()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name or name.endswith(".bias"):
                weight.add_(torch.randn_like(weight) * 0.1)
        gate = model.model.layers[1].mlp.gate.float()
        gate.e_score_correction_bias.copy_(torch.tensor([0.1, -0.17, 0.31, -0.23]))
    source = root / "source"
    model.save_pretrained(source, max_shard_size="48KB")
    file = source / "model.safetensors.index.json"
    index = json.loads(file.read_text())
    if fused_layout:
        # The source exporter writes each family's original tensor names and fused GQA rows.
        assert "model.layers.0.attention.query_key_value.weight" in index["weight_map"]
        assert "model.layers.1.mlp.gate.expert_bias" in index["weight_map"]
        file = source / "config.json"
        payload = json.loads(file.read_text())
        architecture = "Param2MoEForCausalLM" if family == "param2moe" else "SarvamMoEForCausalLM"
        payload.update(architectures=[architecture], num_experts=payload.pop("n_routed_experts"),
                       num_shared_experts=payload.pop("n_shared_experts"), use_qkv_bias=payload.pop("attention_bias"))
        file.write_text(json.dumps(payload))
        from gptqmodel_torch.checkpoint import checkpoint_tensors
        from gptqmodel_torch.llama import decoder_class

        with torch.device("meta"):
            shell = decoder_class(payload)({**payload, "quantization_config": {
                "quant_method": "awq", "version": "gemm", "bits": 4, "group_size": 32,
            }})
        native = model.state_dict()
        for name, weight in checkpoint_tensors(source, model=shell):
            # The loader splits the released fused GQA rows into q/k/v, so the
            # packed name no longer matches the oracle's fused tensor.
            if ".query_key_value." in name:
                continue
            if name in native:
                expected = native[name]
            elif ".experts." not in name:
                candidates = (
                    name.replace(".token_embedding.", ".embed_tokens."),
                    name.replace(".self_attn.out.", ".self_attn.o_proj."),
                    name.replace(".self_attn.q.", ".self_attn.q_proj."),
                    name.replace(".self_attn.k.", ".self_attn.k_proj."),
                    name.replace(".self_attn.v.", ".self_attn.v_proj."),
                    name.replace(".self_attn.out.", ".attention.dense."),
                    name.replace(".self_attn.q_norm.", ".attention.query_layernorm."),
                    name.replace(".self_attn.k_norm.", ".attention.key_layernorm."),
                    name.replace(".shared_experts.gate.", ".shared_experts.gate_proj."),
                    name.replace(".shared_experts.up.", ".shared_experts.up_proj."),
                    name.replace(".shared_experts.down.", ".shared_experts.down_proj."),
                    name.replace(".self_attn.", ".attention."),
                    name.replace(".post_attn_layernorm.", ".post_attention_layernorm."),
                    name.replace(".mlp.router.", ".mlp.gate."),
                    name.replace(".mlp.gate.", ".mlp.gate_proj."),
                    name.replace(".mlp.up.", ".mlp.up_proj."),
                    name.replace(".mlp.down.", ".mlp.down_proj."),
                )
                matched = [candidate for candidate in candidates if candidate in native]
                if not matched:
                    raise AssertionError(f"unmapped canonical key: {name}")
                expected = native[matched[0]]
            else:
                bank, part = name.split(".experts.")
                expert, projection, _ = part.split(".")
                role = projection.removesuffix("_proj")
                if role == "down":
                    expected = native[bank + ".experts.down_proj"][int(expert)]
                else:
                    fused = native[bank + ".experts.gate_up_proj"][int(expert)]
                    expected = fused.chunk(2)[("gate", "up").index(role)]
            torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    else:
        # GLM-4.5 publishes its optional MTP predictor after the causal decoder layers.
        name = "model.layers.2.eh_proj.weight"
        save_file({name: torch.ones(64, 128)}, source / "mtp.safetensors")
        index["weight_map"][name] = "mtp.safetensors"
        file.write_text(json.dumps(index))
    write_tokenizer(source)
    return convert_sharded(source, root / "packed", mode)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_glm4_moe_decode(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_router_precision_is_preserved(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, dtype=torch.float16)
    gate = model.model.layers[1].mlp.router
    assert gate.weight.dtype == gate.e_score_correction_bias.dtype == torch.float32
    torch.testing.assert_close(gate.e_score_correction_bias, torch.tensor([0.1, -0.17, 0.31, -0.23]), rtol=0, atol=0)
    if model.config["model_type"] == "param2moe":
        assert model.lm_head.weight is model.model.token_embedding.weight
