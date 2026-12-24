# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned configuration for the ERNIE 5.5 Flash Preview model."""

import math

from ..configuration import ModelingConfig


_HCA_RATIO = 128
_MLA_RATIO = -2
_MLA_LAYERS = (7, 14, 21, 28, 35, 42)
_RELEASE_RATIOS = tuple(_MLA_RATIO if index in _MLA_LAYERS else _HCA_RATIO for index in range(43))


class Ernie5_5Config(ModelingConfig):
    model_type = "ernie5_5_moe"
    attribute_map = {
        "n_routed_experts": "experts",
        "n_shared_experts": "shared_experts",
        "hybrid_mla_num_attention_heads": "mla_attention_heads",
        "hybrid_mla_num_key_value_heads": "mla_key_value_heads",
        "hybrid_mla_q_lora_rank": "mla_q_lora_rank",
        "hybrid_mla_kv_lora_rank": "mla_kv_lora_rank",
        "hybrid_mla_qk_nope_head_dim": "mla_qk_nope_head_dim",
        "hybrid_mla_qk_rope_head_dim": "mla_qk_rope_head_dim",
        "hybrid_mla_v_head_dim": "mla_v_head_dim",
    }

    vocab_size: int = 201216
    hidden_size: int = 4096
    intermediate_size: int = 14336
    moe_intermediate_size: int = 2048
    moe_latent_size: int = 2048
    num_hidden_layers: int = 43
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    o_groups: int = 8
    o_lora_rank: int = 1024
    qk_nope_head_dim: int = 448
    qk_rope_head_dim: int = 64
    qk_pos_emb_head_dim: int = 64
    v_head_dim: int = 512
    mla_attention_heads: int = 64
    mla_key_value_heads: int = 64
    mla_q_lora_rank: int = 1024
    mla_kv_lora_rank: int = 512
    mla_qk_nope_head_dim: int = 192
    mla_qk_rope_head_dim: int = 64
    mla_v_head_dim: int = 256
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048
    sliding_window: int = 128
    compress_ratios: list[int] | tuple[int, ...] = _RELEASE_RATIOS
    compress_rope_theta: float = 160000.0
    rope_theta: float = 8000000.0
    rope_parameters: dict | None = None
    rope_scaling: dict | None = None
    rope_type: str = "rope"
    rope_interleave: bool = True
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    use_bias: bool = False
    hidden_act: str = "situ"
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    experts: int = 512
    shared_experts: int = 1
    num_experts_per_tok: int = 10
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 3.0
    routed_scaling_factor_learnable: bool = True
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    moe_group_experts: bool = False
    moe_shared_expert_gate: bool = False
    moe_split_feature_routing: bool = True
    moe_token_dispatcher_type: str = "deepep"
    latent_moe_use_norm: bool = True
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    enable_hyper_connections: bool = True
    use_mla: bool = False
    use_vha_attention: bool = True
    use_gated_attn: bool = True
    gated_attn_act: str = "sigmoid"
    gated_attn_use_q_lora: bool = True
    use_qk_norm: bool = True
    qk_norm_type: str = "per_head"
    gated_linear_unit: bool = True
    add_full_attention_sink_bias: bool = True
    use_attn_merger: bool = True
    use_dense_mtp: bool = False
    use_fast_hadamard: bool = True
    csa_dense_mode: bool = True
    hybrid_mla_attention: str = "mqa_dsa"
    experimental_attention_variant: str = "dsv4_hybrid"
    hca_rope_type: str = "yarn"
    mqa_split_kv_b_proj: bool = True
    mtp_shared_last_layer: bool = True
    multimax: str = "lm_head"
    num_nextn_predict_layers: int = 0
    dspark_target_layer_ids: list[int] | tuple[int, ...] = (40, 41, 42)
    dspark_block_size: int = 7
    dspark_noise_token_id: int = 1024
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_num_experts_per_tok: int = 0
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    gptqmodel_ernie_projections: dict | None = None
    gptqmodel_ernie_source_quantization: dict | None = None

    @property
    def checkpoint_quantization(self):
        quantization = getattr(self, "quantization_config", None)
        return {} if quantization is None else quantization

    @property
    def compress_rope_parameters(self):
        scaling = self.rope_scaling or {}
        return {
            "rope_type": "yarn",
            "rope_theta": float(self.compress_rope_theta),
            "original_max_position_embeddings": int(scaling.get("original_max_position_embeddings", 65536)),
            "factor": float(scaling.get("factor", 16.0)),
            "beta_fast": float(scaling.get("beta_fast", 32.0)),
            "beta_slow": float(scaling.get("beta_slow", 1.0)),
        }

    @property
    def mla_layer_ids(self):
        return tuple(index for index, ratio in enumerate(self.compress_ratios) if ratio == _MLA_RATIO)

    def __post_init__(self, **kwargs):
        scaling = dict(self.rope_scaling) if isinstance(self.rope_scaling, dict) else None
        theta = float(self.rope_theta)
        if self.gptqmodel_ernie_projections is None:
            self.gptqmodel_ernie_projections = {}
        super().__post_init__(**kwargs)
        self.rope_parameters = {"rope_type": "default", "rope_theta": theta}
        self.rope_scaling = scaling
        self._validate()

    def _validate(self):
        integer_fields = (
            "vocab_size", "hidden_size", "intermediate_size", "moe_intermediate_size", "moe_latent_size",
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "q_lora_rank",
            "kv_lora_rank", "o_groups", "o_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "qk_pos_emb_head_dim", "v_head_dim", "mla_attention_heads", "mla_key_value_heads",
            "mla_q_lora_rank", "mla_kv_lora_rank", "mla_qk_nope_head_dim", "mla_qk_rope_head_dim",
            "mla_v_head_dim", "index_n_heads", "index_head_dim", "index_topk", "sliding_window",
            "experts", "shared_experts", "experts_per_token", "hc_mult", "hc_sinkhorn_iters",
            "first_k_dense_replace", "moe_layer_freq",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        positive = (
            "vocab_size", "hidden_size", "intermediate_size", "moe_intermediate_size", "moe_latent_size",
            "num_hidden_layers", "num_attention_heads", "head_dim", "q_lora_rank", "kv_lora_rank",
            "o_groups", "o_lora_rank", "mla_attention_heads", "mla_key_value_heads", "mla_q_lora_rank",
            "mla_kv_lora_rank",
            "mla_qk_nope_head_dim", "mla_qk_rope_head_dim", "mla_v_head_dim", "index_n_heads",
            "index_head_dim", "index_topk", "sliding_window", "experts", "shared_experts", "experts_per_token",
        )
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.attention_bias or self.use_bias or self.tie_word_embeddings:
            raise ValueError("ernie5_5_moe projections are bias-free and embeddings are untied")
        if self.hidden_act != "situ" or self.gated_linear_unit is not True:
            raise ValueError("ernie5_5_moe requires the SiTU gated activation")
        if (
            self.scoring_func != "sigmoid"
            or self.n_group != 1
            or self.topk_group != 1
            or self.moe_group_experts
            or self.moe_shared_expert_gate
            or self.shared_experts != 1
        ):
            raise ValueError("ernie5_5_moe requires one sigmoid router group")
        if not self.routed_scaling_factor_learnable or not self.norm_topk_prob:
            raise ValueError("ernie5_5_moe requires learnable expert scales and normalized top-k weights")
        if not self.moe_split_feature_routing or not self.latent_moe_use_norm:
            raise ValueError("ernie5_5_moe requires split-feature routing with a latent norm")
        if self.moe_layer_freq != 1:
            raise ValueError("ernie5_5_moe requires contiguous dense and sparse decoder layers")
        if self.enable_hyper_connections is not True or self.hc_mult < 2 or self.hc_sinkhorn_iters < 1:
            raise ValueError("ernie5_5_moe requires multi-stream hyper connections")
        if self.hc_eps <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("ernie5_5_moe norm epsilons must be positive")
        if self.num_key_value_heads != 1:
            raise ValueError("ernie5_5_moe requires one shared KV stream")
        if self.mla_key_value_heads != self.mla_attention_heads:
            raise ValueError("ernie5_5_moe MLA key and query head counts must match")
        if self.num_nextn_predict_layers != 0:
            raise ValueError("ernie5_5_moe bundles its DSpark draft under mtp")
        if self.multimax != "lm_head":
            raise ValueError("ernie5_5_moe applies MultiMax only to lm_head logits")
        if (
            not self.use_qk_norm
            or self.qk_norm_type != "per_head"
            or not self.use_vha_attention
            or not self.use_gated_attn
            or self.gated_attn_act != "sigmoid"
            or not self.gated_attn_use_q_lora
            or not self.add_full_attention_sink_bias
            or not self.rope_interleave
            or self.hca_rope_type != "yarn"
        ):
            raise ValueError(
                "ernie5_5_moe requires per-head QK norm, VHA, gated attention, sinks, and interleaved YaRN",
            )
        if self.num_attention_heads % self.o_groups or self.o_groups < 1:
            raise ValueError("ernie5_5_moe output groups must divide the attention heads")
        if self.head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError("ernie5_5_moe HCA head_dim must equal nope plus rope dimensions")
        if self.qk_pos_emb_head_dim != self.qk_rope_head_dim or self.qk_rope_head_dim % 2:
            raise ValueError("ernie5_5_moe HCA positional width must be even and match the rope width")
        if self.mla_qk_rope_head_dim % 2 or self.mla_qk_rope_head_dim > self.index_head_dim:
            raise ValueError("ernie5_5_moe MLA/indexer rope geometry is invalid")
        if self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("ernie5_5_moe indexer head width must be a power of two")
        if self.experts_per_token > self.experts:
            raise ValueError("ernie5_5_moe top-k cannot exceed the routed expert count")
        if self.moe_latent_size % 32 or self.moe_intermediate_size % 32:
            raise ValueError("ernie5_5_moe MXFP4 experts must align with 32-element blocks")
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError("ernie5_5_moe first dense layer count is out of range")
        ratios = self.compress_ratios
        if not isinstance(ratios, (list, tuple)) or len(ratios) != self.num_hidden_layers:
            raise ValueError("ernie5_5_moe requires a complete per-layer compression schedule")
        if any(type(ratio) is not int or ratio not in (_HCA_RATIO, _MLA_RATIO) for ratio in ratios):
            raise ValueError("ernie5_5_moe compression ratios must be 128 or -2")
        for name in ("compress_rope_theta", "rope_theta", "activation_situ_beta", "activation_situ_linear_beta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"ernie5_5_moe {name} must be positive and finite")
        if self.rope_scaling is not None:
            scaling = self.rope_scaling
            if not isinstance(scaling, dict) or scaling.get("type", scaling.get("rope_type")) not in ("yarn", "deepseek_yarn"):
                raise ValueError("ernie5_5_moe requires YaRN scaling for HCA layers")
            for key in ("factor", "beta_fast", "beta_slow", "original_max_position_embeddings"):
                value = scaling.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"ernie5_5_moe invalid YaRN {key}")
        targets = self.dspark_target_layer_ids
        if not isinstance(targets, (list, tuple)) or len(set(targets)) != len(targets):
            raise ValueError("ernie5_5_moe dSpark target layers must be unique")
        if (
            type(self.dspark_n_routed_experts) is not int
            or self.dspark_n_routed_experts < 0
            or type(self.dspark_num_experts_per_tok) is not int
            or self.dspark_num_experts_per_tok < 0
        ):
            raise ValueError("ernie5_5_moe invalid DSpark expert configuration")
        if targets and (
            any(type(target) is not int or not 0 <= target < self.num_hidden_layers for target in targets)
            or self.dspark_block_size < 1
            or self.dspark_markov_rank < 1
            or not 0 <= self.dspark_noise_token_id < self.vocab_size
        ):
            raise ValueError("ernie5_5_moe invalid DSpark draft configuration")
        draft_experts = self.dspark_n_routed_experts or self.experts
        draft_topk = self.dspark_num_experts_per_tok or self.experts_per_token
        if draft_topk > draft_experts:
            raise ValueError("ernie5_5_moe DSpark top-k cannot exceed its routed expert count")

    def to_dict(self):
        data = super().to_dict()
        aliases = {
            "experts": "n_routed_experts",
            "shared_experts": "n_shared_experts",
            "mla_attention_heads": "hybrid_mla_num_attention_heads",
            "mla_key_value_heads": "hybrid_mla_num_key_value_heads",
            "mla_q_lora_rank": "hybrid_mla_q_lora_rank",
            "mla_kv_lora_rank": "hybrid_mla_kv_lora_rank",
            "mla_qk_nope_head_dim": "hybrid_mla_qk_nope_head_dim",
            "mla_qk_rope_head_dim": "hybrid_mla_qk_rope_head_dim",
            "mla_v_head_dim": "hybrid_mla_v_head_dim",
        }
        for runtime, checkpoint in aliases.items():
            if runtime in data:
                data[checkpoint] = data.pop(runtime)
        data.pop("compress_rope_parameters", None)
        if data.get("rope_scaling") is not None:
            data.pop("rope_parameters", None)
        return data


__all__ = ["Ernie5_5Config"]
