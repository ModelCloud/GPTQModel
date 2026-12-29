# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for Switch Transformers' capacity-limited T5 stacks."""

from ..t5.configuration import T5Config, T5StackConfig


class SwitchStackConfig(T5StackConfig):
    model_type = "switch_stack"
    sparse_step: int = 0
    num_experts: int = 8
    expert_capacity: int = 64
    router_bias: bool = False
    router_dtype: str = "float32"
    router_jitter_noise: float = 0.0

    def is_sparse(self, layer_index):
        return self.sparse_step == 1 or (self.sparse_step > 1 and layer_index % self.sparse_step == 1)


class SwitchTransformersConfig(T5Config):
    model_type = "switch_transformers"
    _stack_config_class = SwitchStackConfig
    d_model: int = 768
    d_ff: int = 2048
    num_heads: int = 12
    num_layers: int = 12
    num_decoder_layers: int | None = 12
    num_experts: int = 8
    num_sparse_encoder_layers: int = 3
    num_sparse_decoder_layers: int = 3
    encoder_sparse_step: int | None = None
    decoder_sparse_step: int | None = None
    expert_capacity: int = 64
    num_selected_experts: int = 1
    router_bias: bool = False
    router_dtype: str = "float32"
    router_jitter_noise: float = 0.01
    router_ignore_padding_tokens: bool = False
    batch_prioritized_routing: bool = False
    add_router_probs: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.num_experts < 1 or self.expert_capacity < 1 or self.num_selected_experts != 1:
            raise ValueError("Switch Transformers requires positive top-1 expert routing and capacity")
        if self.router_dtype not in {"float32", "float16", "bfloat16"} or not 0 <= self.router_jitter_noise < 1:
            raise ValueError("Invalid Switch Transformers router dtype or jitter")
        if self.decoder.gated_mlp:
            raise ValueError("Switch Transformers requires the released non-gated feed-forward layout")
        if self.router_ignore_padding_tokens or self.batch_prioritized_routing or self.add_router_probs:
            raise ValueError("Switch Transformers supports position-ordered routing and text generation")
        for stack, count, explicit_step in (
            (self.encoder, self.num_sparse_encoder_layers, self.encoder_sparse_step),
            (self.decoder, self.num_sparse_decoder_layers, self.decoder_sparse_step),
        ):
            if not 0 <= count <= stack.layers_hidden or (explicit_step is not None and explicit_step < 0):
                raise ValueError("Invalid Switch Transformers sparse block schedule")
            stack.sparse_step = (stack.layers_hidden // count if count else 0) if explicit_step is None else explicit_step
            stack.num_experts = self.num_experts
            stack.expert_capacity = self.expert_capacity
            stack.router_bias = self.router_bias
            stack.router_dtype = self.router_dtype
            stack.router_jitter_noise = self.router_jitter_noise
