# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Marian translation decoders with paired source and target inputs."""

import torch
from torch import nn

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.marian.checkpoint import checkpoint_key
from .seq_decoders import MarianQModel


class MarianTranslationQModel(BaseQModel):
    loader = DecoderCheckpointLoader(
        config_class=MarianQModel.loader.config_class,
        model_class="gptqmodel.models.ports.marian.modeling.MarianMTModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ["model", "decoder", "layers", "#", {
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "self_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "cross_attn_layer_norm:!": (),
        "mlp": ("up:5", "down:6"),
        "final_layernorm:!": (),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        if not (config.share_encoder_decoder_embeddings and config.tie_word_embeddings):
            return super().get_lazy_checkpoint_aliases(config)
        return tuple(
            (r"^model\.shared(?=\.|$)", f"model.{side}.{leaf}")
            for side in ("decoder", "encoder")
            for leaf in ("embed_tokens", "token_embedding")
        )

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "model.encoder"]

    def pre_quantize_generate_hook_start(self):
        source = self.checkpoint_source
        if source is not None:
            for side in ("encoder", "decoder"):
                path = f"model.{side}.position_embedding"
                table = self.model.get_submodule(path)
                if table.weight.is_meta and source.resolve_tensor_source(path, "weight")[0] is None:
                    # Some releases omit their deterministic position tables.
                    table.weight = nn.Parameter(torch.empty_like(table.weight, device="cpu"), requires_grad=False)
                    table.reset_parameters()
        super().pre_quantize_generate_hook_start()

    def awq_fold_declarations(self, layer):
        return []


def marian_definition(architectures):
    if architectures == ["MarianMTModel"]:
        return MarianTranslationQModel
    return MarianQModel
