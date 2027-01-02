# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The temporal causal decoder used by Moshi, accepting text or fused embeddings."""
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.moshi import MoshiProjection
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..inkling2_loop.conversion import CheckpointRename
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..native.mistral.modeling_mistral import MistralAttn, MistralModel
from ..runtime import (
    GradientCheckpointingLayer,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)


_CHECKPOINT_CONVERSION_MAPPING = [
    CheckpointRename(source_patterns=r"\.mlp\.fc1\.", target_patterns=r".mlp.fused_gate_up."),
    CheckpointRename(source_patterns=r"\.mlp\.fc2\.", target_patterns=r".mlp.down."),
]
if get_checkpoint_conversion_mapping("moshi") is None:
    register_checkpoint_conversion_mapping("moshi", _CHECKPOINT_CONVERSION_MAPPING)


class MoshiConfig(LlamaConfig):
    model_type = "moshi"
    ffn_dim: int = 22528
    num_hidden_layers: int = 32
    hidden_size: int = 4096
    num_attention_heads: int = 32
    max_position_embeddings: int = 3000
    sliding_window: int = 3000
    rms_norm_eps: float = 1e-8
    num_codebooks: int = 8
    audio_vocab_size: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    audio_encoder_config: dict | None = None
    depth_decoder_config: dict | None = None
    base_model_tp_plan = {}


class MoshiMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fused_gate_up = nn.Linear(config.hidden_size, config.ffn_dim, bias=False)
        self.down = nn.Linear(config.ffn_dim // 2, config.hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate, value = self.fused_gate_up(x).chunk(2, dim=-1)
        return self.down(self.act(gate) * value)


class MoshiDecoderLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, index):
        super().__init__()
        self.self_attn = MistralAttn(config, index)
        for name in ("q", "k", "v", "out"):
            setattr(self.self_attn, name, MoshiProjection(getattr(self.self_attn, name)))
        self.mlp = MoshiMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class MoshiModel(LlamaModelBase):
    config_class = MoshiConfig
    output_class = MistralModel.output_class
    no_split_modules = ["MoshiDecoderLayer"]
    _can_record_outputs = {"hidden_states": MoshiDecoderLayer, "attentions": MistralAttn}
    forward = MistralModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab + 1, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(MoshiDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class MoshiForCausalLM(LlamaForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MoshiConfig
    no_split_modules = MoshiModel.no_split_modules
    _can_record_outputs = MoshiModel._can_record_outputs

    def __init__(self, config):
        if "MoshiForConditionalGeneration" in (config.architectures or ()):
            raise ValueError("MoshiForCausalLM requires the temporal decoder checkpoint. "
                             "Save the composite model's decoder with decoder.save_pretrained() first.")
        LlamaModelBase.__init__(self, config)
        self.model = MoshiModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
