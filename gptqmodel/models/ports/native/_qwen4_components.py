# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared hyperconnections and prompt-dependent token embeddings for Qwen4."""


from torch import nn
from transformers import initialization as init

from gptqmodel_torch.qwen4_ops import (
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRMSNormGated,
    apply_rotary_pos_emb,
)
from gptqmodel_torch.qwen4_ple import TorchNGramEmbedding, TorchPLELayer

from ._qwen_delta import GatedDeltaNet
from ._qwen_hybrid import HybridMoE, HybridMultimodalRotaryEmbedding, HybridPreTrainedModel
from .qwen2.modeling_qwen2 import eager_attention_forward
from .qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from .qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from .qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeTopKRouter, load_balancing_loss_func
from .qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpVisionConfig


class Qwen4ExpTextMLP(Qwen2MoeMLP):
    pass


class Qwen4ExpTextExperts(Qwen3MoeExperts):
    pass


class Qwen4ExpTextTopKRouter(Qwen3MoeTopKRouter):
    pass


class Qwen4ExpTextGatedDeltaNet(GatedDeltaNet):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.norm = Qwen4ExpTextRMSNormGated(
            self.head_v_dim, config.rms_norm_eps, getattr(config, "output_gate_type", None) or config.hidden_act
        )


class Qwen4ExpTextSparseMoeBlock(HybridMoE):
    mlp_class = Qwen4ExpTextMLP
    experts_class = Qwen4ExpTextExperts
    router_class = Qwen4ExpTextTopKRouter


class Qwen4ExpTextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


class Qwen4ExpTextNGramEmbedding(TorchNGramEmbedding):
    @staticmethod
    def make_embedding(config, rows, width):
        bits = getattr(config, "engram_bits", None)
        if bits is None:
            return nn.Embedding(rows, width)
        from ....utils.engram import PackedEngramEmbedding
        return PackedEngramEmbedding(rows, width, bits)


class Qwen4ExpTextPLELayer(TorchPLELayer):
    embedding_class = Qwen4ExpTextNGramEmbedding


class Qwen4ExpPreTrainedModel(HybridPreTrainedModel):
    config_class = Qwen4ExpConfig

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen4ExpTextPLELayer):
            init.zeros_(module.conv1d.weight)


class Qwen4ExpVisionModel(Qwen3_5VisionModel, Qwen4ExpPreTrainedModel):
    config_class = Qwen4ExpVisionConfig


__all__ = [
    "Qwen4ExpConfig",
    "Qwen4ExpPreTrainedModel",
    "Qwen4ExpTextExperts",
    "Qwen4ExpTextGatedDeltaNet",
    "Qwen4ExpTextGatedResidual",
    "Qwen4ExpTextMLP",
    "Qwen4ExpTextNGramEmbedding",
    "Qwen4ExpTextPLELayer",
    "Qwen4ExpTextRMSNorm",
    "Qwen4ExpTextRMSNormGated",
    "Qwen4ExpTextRotaryEmbedding",
    "Qwen4ExpTextSparseMoeBlock",
    "Qwen4ExpTextTopKRouter",
    "Qwen4ExpVisionConfig",
    "Qwen4ExpVisionModel",
    "apply_rotary_pos_emb",
    "eager_attention_forward",
    "load_balancing_loss_func",
]
