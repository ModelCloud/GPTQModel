# SPDX-License-Identifier: Apache-2.0
from dataclasses import field

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..native.qwen2.modeling_qwen2 import Qwen2Attn, Qwen2Model
from ..runtime import GenerationMixin, GradientCheckpointingLayer
from ..runtime.parallel_plan import ParallelPlan


class CwmConfig(LlamaConfig):
    model_type = "cwm"
    vocab_size: int = 128256
    hidden_size: int = 6144
    intermediate_size: int = 21504
    num_hidden_layers: int = 64
    num_attention_heads: int = 48
    num_key_value_heads: int | None = 8
    max_position_embeddings: int = 131072
    head_dim: int | None = 128
    rms_norm_eps: float = 1e-5
    sliding_window: int = 8192
    layer_types: list[str] | None = None
    bos_token_id: int | None = 128000
    eos_token_id: int | list[int] | None = field(default_factory=lambda: [128001, 128008, 128009])

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = ["full_attention" if i % 4 == 0 else "sliding_attention" for i in range(self.num_hidden_layers)]
        if self.rope_parameters is None:
            self.rope_parameters = {
                "rope_type": "llama3", "rope_theta": 1000000.0, "factor": 16.0,
                "original_max_position_embeddings": 8192, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            }
        super().__post_init__(**kwargs)


class _CwmAttn(LlamaAttn):
    forward = Qwen2Attn.forward

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None


class _CwmLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = _CwmAttn(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class CwmModel(LlamaModelBase):
    config_class = CwmConfig
    forward = Qwen2Model.forward
    no_split_modules = ["_CwmLayer"]
    _can_record_outputs = {"hidden_states": _CwmLayer, "attentions": _CwmAttn}

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(_CwmLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.gradient_checkpointing = False
        self.post_init()


class CwmForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head(fsdp=False)
    no_split_modules = CwmModel.no_split_modules
    _can_record_outputs = CwmModel._can_record_outputs
    config_class = CwmConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = CwmModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
