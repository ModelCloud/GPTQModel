# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 Flash configuration and release geometry validation."""

from __future__ import annotations

import math
from dataclasses import field

from ..configuration import ModelingConfig


__all__ = ["Ernie5_5Config"]


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_float(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _nonnegative_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


class Ernie5_5Config(ModelingConfig):
    model_type = "ernie5_5_moe"

    dtype: str = "bfloat16"
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    add_full_attention_sink_bias: bool = True
    attention_bias: bool = False
    bos_token_id: int = 1
    compress_ratios: list[int] | tuple[int, ...] = (
        128, 128, 128, 128, 128, 128, 128, -2, 128, 128,
        128, 128, 128, 128, -2, 128, 128, 128, 128, 128,
        128, -2, 128, 128, 128, 128, 128, 128, -2, 128,
        128, 128, 128, 128, 128, -2, 128, 128, 128, 128,
        128, 128, -2,
    )
    compress_rope_theta: float = 160000.0
    csa_dense_mode: bool = True
    dspark_block_size: int = 7
    dspark_markov_rank: int = 256
    dspark_noise_token_id: int = 1024
    dspark_target_layer_ids: list[int] | tuple[int, ...] = (40, 41, 42)
    enable_hyper_connections: bool = True
    eos_token_id: int = 2
    experimental_attention_variant: str = "dsv4_hybrid"
    first_k_dense_replace: int = 1
    gated_attn_act: str = "sigmoid"
    gated_attn_use_q_lora: bool = True
    gated_linear_unit: bool = True
    hc_eps: float = 1e-6
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hca_rope_type: str = "yarn"
    head_dim: int = 512
    hidden_act: str = "situ"
    hidden_size: int = 4096
    hybrid_mla_attention: str = "mqa_dsa"
    hybrid_mla_kv_lora_rank: int | None = 512
    hybrid_mla_num_attention_heads: int | None = 64
    hybrid_mla_num_key_value_heads: int | None = 64
    hybrid_mla_q_lora_rank: int | None = 1024
    hybrid_mla_qk_nope_head_dim: int | None = 192
    hybrid_mla_qk_rope_head_dim: int | None = 64
    hybrid_mla_v_head_dim: int | None = 256
    index_head_dim: int = 128
    index_n_heads: int = 64
    index_topk: int = 2048
    intermediate_size: int = 14336
    kv_lora_rank: int = 512
    latent_moe_use_norm: bool = True
    max_position_embeddings: int = 1048576
    moe_group_experts: bool = False
    moe_intermediate_size: int = 2048
    moe_latent_size: int = 2048
    moe_layer_freq: int = 1
    moe_shared_expert_gate: bool = False
    moe_split_feature_routing: bool = True
    moe_token_dispatcher_type: str = "deepep"
    mqa_split_kv_b_proj: bool = True
    mtp_shared_last_layer: bool = True
    multimax: str = "lm_head"
    n_group: int = 1
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    norm_topk_prob: bool = True
    num_attention_heads: int = 64
    num_experts_per_tok: int = 10
    num_hidden_layers: int = 43
    num_key_value_heads: int = 1
    num_nextn_predict_layers: int = 0
    o_groups: int = 8
    o_lora_rank: int = 1024
    pad_token_id: int = 0
    q_lora_rank: int = 1024
    qk_nope_head_dim: int = 448
    qk_norm_type: str = "per_head"
    qk_pos_emb_head_dim: int = 64
    qk_rope_head_dim: int = 64
    rms_norm_eps: float = 1e-6
    rope_interleave: bool = True
    rope_parameters: dict | None = None
    rope_theta: float = 8000000.0
    rope_type: str = "rope"
    rotary_base: float = 8000000.0
    rotary_percent: float = 1.0
    routed_scaling_factor: float = 3.0
    routed_scaling_factor_learnable: bool = True
    scoring_func: str = "sigmoid"
    sliding_window: int = 128
    tie_word_embeddings: bool = False
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    transformers_version: str = "4.46.1"
    use_attn_merger: bool = True
    use_bias: bool = False
    use_cache: bool = True
    use_dense_mtp: bool = False
    use_fast_hadamard: bool = True
    use_gated_attn: bool = True
    use_mla: bool = False
    use_qk_norm: bool = True
    use_vha_attention: bool = True
    v_head_dim: int = 512
    vocab_size: int = 201216
    quantization_config: dict | None = field(
        default_factory=lambda: {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "expert_dtype": "mxfp4",
            "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    gptqmodel_ernie_projections: dict | None = None
    gptqmodel_ernie_source_quantization: dict | None = None
    dspark_n_routed_experts: int = 0
    dspark_num_experts_per_tok: int = 0

    @property
    def rope_yarn_factor(self):
        if isinstance(self.rope_parameters, dict) and "factor" in self.rope_parameters:
            return float(self.rope_parameters["factor"])
        return 16.0

    @property
    def rope_yarn_beta_fast(self):
        if isinstance(self.rope_parameters, dict) and "beta_fast" in self.rope_parameters:
            return float(self.rope_parameters["beta_fast"])
        return 32.0

    @property
    def rope_yarn_beta_slow(self):
        if isinstance(self.rope_parameters, dict) and "beta_slow" in self.rope_parameters:
            return float(self.rope_parameters["beta_slow"])
        return 1.0

    @property
    def rope_yarn_original_max_position_embeddings(self):
        if (
            isinstance(self.rope_parameters, dict)
            and "original_max_position_embeddings" in self.rope_parameters
        ):
            return float(self.rope_parameters["original_max_position_embeddings"])
        return 65536.0

    @property
    def checkpoint_quantization(self):
        return self.quantization_config or {}

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures is None:
            self.architectures = ["Ernie5_5_MoeForCausalLM"]
        if self.quantization_config is None:
            self.quantization_config = {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "expert_dtype": "mxfp4",
                "scale_fmt": "ue8m0",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            }
        else:
            self.quantization_config = dict(self.quantization_config)
        if self.rope_parameters is None:
            rope_parameters = {}
        elif isinstance(self.rope_parameters, dict):
            rope_parameters = dict(self.rope_parameters)
        else:
            raise ValueError("ERNIE rope_parameters must be a mapping")
        legacy_type = rope_parameters.get("type")
        scaling_type = rope_parameters.get("rope_type")
        if legacy_type not in (None, "yarn") or scaling_type not in (None, "yarn", "default"):
            raise ValueError("ERNIE HCA rotary scaling must use YaRN")
        rope_parameters["type"] = "yarn"
        rope_parameters["rope_type"] = "yarn"
        rope_parameters["rope_theta"] = float(self.rope_theta)
        rope_parameters.setdefault("factor", 16)
        rope_parameters.setdefault("beta_fast", 32)
        rope_parameters.setdefault("beta_slow", 1)
        rope_parameters.setdefault("original_max_position_embeddings", 65536)
        self.rope_parameters = rope_parameters
        if self.gptqmodel_ernie_projections is None:
            self.gptqmodel_ernie_projections = {}
        if self.hybrid_mla_num_attention_heads is None:
            self.hybrid_mla_num_attention_heads = self.num_attention_heads
        if self.hybrid_mla_num_key_value_heads is None:
            self.hybrid_mla_num_key_value_heads = self.hybrid_mla_num_attention_heads
        if self.hybrid_mla_q_lora_rank is None:
            self.hybrid_mla_q_lora_rank = self.q_lora_rank
        if self.hybrid_mla_kv_lora_rank is None:
            self.hybrid_mla_kv_lora_rank = self.kv_lora_rank
        if self.hybrid_mla_qk_nope_head_dim is None:
            self.hybrid_mla_qk_nope_head_dim = self.qk_nope_head_dim
        if self.hybrid_mla_qk_rope_head_dim is None:
            self.hybrid_mla_qk_rope_head_dim = self.qk_rope_head_dim
        if self.hybrid_mla_v_head_dim is None:
            self.hybrid_mla_v_head_dim = self.v_head_dim
        self._validate()

    def _validate(self):
        for name, value in (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("moe_latent_size", self.moe_latent_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("q_lora_rank", self.q_lora_rank),
            ("kv_lora_rank", self.kv_lora_rank),
            ("o_lora_rank", self.o_lora_rank),
            ("o_groups", self.o_groups),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("qk_pos_emb_head_dim", self.qk_pos_emb_head_dim),
            ("v_head_dim", self.v_head_dim),
            ("hybrid_mla_num_attention_heads", self.hybrid_mla_num_attention_heads),
            ("hybrid_mla_num_key_value_heads", self.hybrid_mla_num_key_value_heads),
            ("hybrid_mla_q_lora_rank", self.hybrid_mla_q_lora_rank),
            ("hybrid_mla_kv_lora_rank", self.hybrid_mla_kv_lora_rank),
            ("hybrid_mla_qk_nope_head_dim", self.hybrid_mla_qk_nope_head_dim),
            ("hybrid_mla_qk_rope_head_dim", self.hybrid_mla_qk_rope_head_dim),
            ("hybrid_mla_v_head_dim", self.hybrid_mla_v_head_dim),
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
            ("index_topk", self.index_topk),
            ("sliding_window", self.sliding_window),
            ("n_routed_experts", self.n_routed_experts),
            ("n_shared_experts", self.n_shared_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("n_group", self.n_group),
            ("topk_group", self.topk_group),
            ("moe_layer_freq", self.moe_layer_freq),
            ("hc_mult", self.hc_mult),
            ("hc_sinkhorn_iters", self.hc_sinkhorn_iters),
            ("max_position_embeddings", self.max_position_embeddings),
            ("dspark_block_size", self.dspark_block_size),
            ("dspark_markov_rank", self.dspark_markov_rank),
        ):
            _positive_int(name, value)
        for name, value in (
            ("rms_norm_eps", self.rms_norm_eps),
            ("hc_eps", self.hc_eps),
            ("rope_theta", self.rope_theta),
            ("rotary_base", self.rotary_base),
            ("rotary_percent", self.rotary_percent),
            ("compress_rope_theta", self.compress_rope_theta),
            ("activation_situ_beta", self.activation_situ_beta),
            ("activation_situ_linear_beta", self.activation_situ_linear_beta),
            ("rope_yarn_factor", self.rope_yarn_factor),
            ("rope_yarn_beta_fast", self.rope_yarn_beta_fast),
            ("rope_yarn_beta_slow", self.rope_yarn_beta_slow),
            ("rope_yarn_original_max_position_embeddings", self.rope_yarn_original_max_position_embeddings),
        ):
            _positive_float(name, value)
        if self.num_key_value_heads != 1:
            raise ValueError("ERNIE HCA requires one shared KV stream")
        if self.hybrid_mla_num_attention_heads != self.hybrid_mla_num_key_value_heads:
            raise ValueError("ERNIE MLA query and KV head counts must match")
        if self.attention_bias or self.use_bias or self.tie_word_embeddings:
            raise ValueError("ERNIE requires bias-free projections and untied embeddings")
        if self.hidden_act != "situ" or not self.gated_linear_unit:
            raise ValueError("ERNIE requires the SiTU gated activation")
        if self.moe_layer_freq != 1 or self.moe_group_experts or self.moe_shared_expert_gate:
            raise ValueError("ERNIE requires contiguous MoE layers with one ungated shared expert")
        if not self.moe_split_feature_routing or not self.latent_moe_use_norm or not self.routed_scaling_factor_learnable:
            raise ValueError("ERNIE requires split-feature routing, a latent norm and learned expert scales")
        if not self.enable_hyper_connections:
            raise ValueError("ERNIE requires hyper-connections")
        if (
            not self.use_qk_norm or self.qk_norm_type != "per_head" or not self.use_vha_attention
            or not self.use_gated_attn or self.gated_attn_act != "sigmoid" or not self.gated_attn_use_q_lora
            or not self.add_full_attention_sink_bias or not self.rope_interleave or self.hca_rope_type != "yarn"
        ):
            raise ValueError("ERNIE requires per-head QK norm, VHA, gated attention, sinks and interleaved YaRN")
        if self.num_nextn_predict_layers != 0 or self.multimax != "lm_head":
            raise ValueError("ERNIE requires the DSpark draft layout and MultiMax output head")
        for name, heads in (
            ("num_attention_heads", self.num_attention_heads),
            ("hybrid_mla_num_attention_heads", self.hybrid_mla_num_attention_heads),
        ):
            if heads % self.o_groups:
                raise ValueError(f"ERNIE o_groups must divide {name}")
        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.head_dim:
            raise ValueError("ERNIE HCA plain and rotary head widths must sum to head_dim")
        for name, width in (
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("qk_pos_emb_head_dim", self.qk_pos_emb_head_dim),
            ("hybrid_mla_qk_rope_head_dim", self.hybrid_mla_qk_rope_head_dim),
        ):
            if width % 2:
                raise ValueError(f"ERNIE {name} must be even")
        if self.qk_pos_emb_head_dim != self.qk_rope_head_dim:
            raise ValueError("ERNIE HCA positional width must match the rotary width")
        if self.hybrid_mla_qk_rope_head_dim > self.index_head_dim:
            raise ValueError("ERNIE MLA rotary width cannot exceed the index head width")
        if self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("ERNIE index width must be a power of two")
        if self.moe_latent_size % 32 or self.moe_intermediate_size % 32:
            raise ValueError("ERNIE expert inputs must align with 32-value blocks")
        if self.n_shared_experts != 1:
            raise ValueError("ERNIE MoE requires one shared expert")
        if self.scoring_func != "sigmoid" or self.n_group != 1 or self.topk_group != 1:
            raise ValueError("ERNIE routing requires normalized sigmoid selection in one group")
        if not self.norm_topk_prob:
            raise ValueError("ERNIE routing requires normalized top-k scores")
        if not (1 <= self.num_experts_per_tok <= self.n_routed_experts):
            raise ValueError("ERNIE top-k expert count is out of range")
        if self.hc_mult < 2:
            raise ValueError("ERNIE hyper-connections require at least two streams")
        if not isinstance(self.compress_ratios, (list, tuple)):
            raise ValueError("ERNIE compress_ratios must be a sequence")
        schedule = tuple(self.compress_ratios)
        if any(not isinstance(ratio, int) or isinstance(ratio, bool) for ratio in schedule):
            raise ValueError("ERNIE compress_ratios entries must be integers")
        if len(schedule) != self.num_hidden_layers:
            raise ValueError("ERNIE compress_ratios must cover every decoder layer")
        if any(ratio not in (128, -2) for ratio in schedule):
            raise ValueError("ERNIE compress_ratios entries must be 128 or -2")
        if (
            not isinstance(self.first_k_dense_replace, int)
            or isinstance(self.first_k_dense_replace, bool)
        ):
            raise ValueError("ERNIE first_k_dense_replace must be an integer")
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError("ERNIE first_k_dense_replace is out of range")
        if not isinstance(self.dspark_target_layer_ids, (list, tuple)):
            raise ValueError("ERNIE draft tap IDs must be a sequence")
        targets = tuple(self.dspark_target_layer_ids)
        if any(not isinstance(index, int) or isinstance(index, bool) for index in targets):
            raise ValueError("ERNIE draft tap IDs must be integers")
        if len(set(targets)) != len(targets):
            raise ValueError("ERNIE draft tap IDs must be unique")
        if any(index < 0 or index >= self.num_hidden_layers for index in targets):
            raise ValueError("ERNIE draft tap ID is out of range")
        if (
            not isinstance(self.dspark_noise_token_id, int)
            or isinstance(self.dspark_noise_token_id, bool)
        ):
            raise ValueError("ERNIE draft noise token must be an integer")
        if not 0 <= self.dspark_noise_token_id < self.vocab_size:
            raise ValueError("ERNIE draft noise token is outside the vocabulary")
        _nonnegative_int("dspark_n_routed_experts", self.dspark_n_routed_experts)
        _nonnegative_int("dspark_num_experts_per_tok", self.dspark_num_experts_per_tok)
        if targets:
            routed = self.dspark_n_routed_experts or self.n_routed_experts
            selected = self.dspark_num_experts_per_tok or self.num_experts_per_tok
            if routed <= 0 or not 1 <= selected <= routed:
                raise ValueError("ERNIE draft expert routing is out of range")
