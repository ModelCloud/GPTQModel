# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .hy_v4_vl import HYV4VLQModel


class HYV4QModel(HYV4VLQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.hy_v4.HYV4Config",
        model_class="gptqmodel.models.ports.hy_v4.HYV4ForCausalLM",
    )
    require_load_processor = False
    conversation_calibration = False
    modality = [MODALITY.TEXT]
    module_tree = ["model", *HYV4VLQModel.module_tree[2:]]
    rotary_embedding = "model.rotary_emb"
    pre_lm_head_norm_module = "model.norm"
    calibration_device_modules = ("model.token_embedding", "model.rotary_emb", "model.hc_head")
    lazy_checkpoint_aliases = tuple(
        (local.replace(r"model\.language_model\.", r"model\."), released)
        for local, released in HYV4VLQModel.lazy_checkpoint_aliases
    )

    decoder_path = "model"
