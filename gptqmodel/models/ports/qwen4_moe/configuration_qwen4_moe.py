# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..qwen4.configuration_qwen4 import Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig


class Qwen4MoeTextConfig(Qwen4TextConfig):
    model_type = "qwen4_moe_text"

    def __init__(
        self, moe_intermediate_size=512, shared_expert_intermediate_size=512,
        num_experts=256, num_experts_per_tok=8, norm_topk_prob=True,
        output_router_logits=False, router_aux_loss_coef=0.001, indexer_n_heads=4,
        ple_layer_ids=None, ple_embed_dim=None, ple_conv_kernel_size=4,
        ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=20000000,
        make_ngram_vocab_size_divisible_by=128, seed=1234, split_ngram_parts=512, **kwargs,
    ):
        super().__init__(indexer_n_heads=indexer_n_heads, **kwargs)
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_experts, self.num_experts_per_tok = num_experts, num_experts_per_tok
        self.norm_topk_prob, self.output_router_logits = norm_topk_prob, output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.ple_layer_ids = sorted(set(ple_layer_ids or ()))
        self.ple_embed_dim = self.hidden_size if ple_embed_dim is None else ple_embed_dim
        self.ple_conv_kernel_size, self.ngram_size, self.heads_per_ngram = ple_conv_kernel_size, ngram_size, heads_per_ngram
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.seed, self.split_ngram_parts = seed, split_ngram_parts
        self.number_of_conv_states = 3 if self.ple_layer_ids else 1
        if not 0 < num_experts_per_tok <= num_experts:
            raise ValueError("Qwen4 MoE needs a positive top-k within its expert count")
        if any(not 1 <= layer <= self.num_hidden_layers for layer in self.ple_layer_ids):
            raise ValueError("Qwen4 MoE PLE layers use one-based decoder indices")
        if self.ple_layer_ids and any(self.layer_types[layer - 1] != "linear_attention" for layer in self.ple_layer_ids):
            raise ValueError("Qwen4 MoE PLE requires a convolution cache")


class Qwen4MoeVisionConfig(Qwen4VisionConfig):
    model_type = "qwen4_moe_vision"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeConfig(Qwen4Config):
    model_type = "qwen4_moe"
    sub_configs = {"text_config": Qwen4MoeTextConfig, "vision_config": Qwen4MoeVisionConfig}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
