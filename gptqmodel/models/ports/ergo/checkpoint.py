# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Amazon's original names and matrix orientation under the released layer layout."""
from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming


def release_weights(config):
    yield "model.embed_tokens.weight", "tok_embeddings.weight", False
    yield "model.norm.weight", "norm.weight", False
    yield "lm_head.weight", "output.weight", False
    for i, kind in enumerate(config.mlp_layer_types):
        names = [
            ("self_attn.qkv_proj.weight", "attention.wqkv.weight", False),
            ("self_attn.o_proj.weight", "attention.wo.weight", False),
            ("self_attn.q_norm.weight", "attention.q_norm.weight", False),
            ("self_attn.k_norm.weight", "attention.k_norm.weight", False),
            ("input_layernorm.weight", "attention_norm.weight", False),
            ("post_attention_layernorm.weight", "post_attention_norm.weight", False),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight", False),
            ("post_feedforward_layernorm.weight", "post_ffn_norm.weight", False),
            ("attention_residual_gate.weight", "post_attention_residual.scale", False),
            ("feedforward_residual_gate.weight", "post_ffn_residual.scale", False),
        ]
        if kind == "dense":
            names.extend([("mlp.up_proj.weight", "feed_forward.up.weight", False),
                          ("mlp.down_proj.weight", "feed_forward.down.weight", False)])
        else:
            names.extend([
                ("mlp.gate.linear.weight", "feed_forward.gate_kernel", True),
                ("mlp.gate.e_score_correction_bias", "feed_forward.router_bias", False),
                ("mlp.shared_experts.norm.weight", "feed_forward.shared_expert_output_norm.scale", False),
                ("mlp.experts.post_expert_norm.weight", "feed_forward.expert_output_norm.scale", False),
            ])
            for p in ("up_proj", "down_proj"):
                names.append((f"mlp.shared_experts.{p}.weight", f"feed_forward.shared_{p}", True))
                names.append((f"mlp.experts.{p}", f"feed_forward.{p}", False))
                if config.expert_format == "mxfp4":
                    names.append((f"mlp.experts.{p}_scale", f"feed_forward.{p}_scale", False))
        for runtime, source, transpose in names:
            yield f"model.layers.{i}.{runtime}", f"layers.{i}.{source}", transpose


def weight_mapping(config):
    result = []
    for runtime, source, transpose in release_weights(config):
        pattern = "^" + source.replace(".", r"\.")
        result.append(WeightConverter(pattern, runtime, operations=[Transpose()])
                      if transpose else WeightRenaming(pattern, runtime))
    return result
