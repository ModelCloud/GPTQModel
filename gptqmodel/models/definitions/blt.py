# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from .llama import LlamaQModel


class BltQModel(BaseQModel):
    """Quantize the global latent transformer on patch representations produced from calibration bytes."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blt.BltConfig", model_class="gptqmodel.models.ports.blt.BltForCausalLM"
    )
    calibration_inputs = "tensor_kwargs"
    calibration_device_modules = (
        "model.encoder_hash_tok_embedding",
        "model.patcher",
        "model.local_encoder",
        "model.global_transformer.token_embedding_projection",
        "model.global_transformer.rotary_emb",
    )
    module_tree = ["model", "global_transformer", *LlamaQModel.module_tree[1:]]
    pre_lm_head_norm_module = "model.local_decoder.norm"

    def awq_fold_declarations(self, layer):
        # Preserve the patch representation; every global projection gets plain quantization.
        return []
