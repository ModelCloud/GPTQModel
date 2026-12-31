# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .persimmon import PersimmonQModel


class FuyuQModel(PersimmonQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.fuyu.FuyuConfig",
        model_class="gptqmodel.models.ports.fuyu.FuyuForCausalLM",
        processor_class="gptqmodel.models.ports.fuyu.processing.FuyuProcessor",
        tokenizer_class="gptqmodel.models.ports.fuyu.tokenization_fuyu.FuyuTokenizer",
    )
    conversation_calibration = True
    accept_processor_calibration_rows = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    module_tree = ["model", "language_model", *PersimmonQModel.module_tree[1:]]
    pre_lm_head_norm_module = "model.language_model.final_layernorm"
    rotary_embedding = "model.language_model.rotary_emb"
    calibration_device_modules = (
        "model.language_model.token_embedding", "model.language_model.rotary_emb", "model.vision_embed_tokens",
    )
    lazy_checkpoint_aliases = (
        (r"^model\.language_model\.(.+)$", r"language_model.model.\1"),
        (r"^model\.vision_embed_tokens\.(.+)$", r"vision_embed_tokens.\1"),
        (r"^lm_head\.weight$", r"language_model.lm_head.weight"),
    )
