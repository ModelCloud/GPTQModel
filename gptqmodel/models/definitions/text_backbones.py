# SPDX-License-Identifier: Apache-2.0
"""Quantization definitions for separately saved text-only decoder checkpoints."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from .cohere_compass import CohereCompassQModel
from .dots3_note import Dots3NoteQModel
from .inkling import InklingMMQModel
from .inkling2 import Inkling2QModel
from .inkling2_loop import Inkling2LoopQModel
from .minimax_m3_vl import MiniMaxM3VLGPTQ


class _TextBackbone:
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    require_load_processor = False
    conversation_calibration = False
    modality = [MODALITY.TEXT]
    pre_lm_head_norm_module = "model.norm"
    calibration_device_modules = ("model.token_embedding",)
    prepare_dataset = BaseQModel.prepare_dataset


class CohereCompassTextQModel(_TextBackbone, CohereCompassQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", *CohereCompassQModel.module_tree[2:]]
    calibration_device_modules = ("model.token_embedding", "model.norm", "model.rotary_emb")


class Dots3NoteTextQModel(Dots3NoteQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    shared_input_verified_model_types = frozenset({"dots3_note_text"})
    out_of_model_tensors = {}


class InklingTextQModel(_TextBackbone, InklingMMQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    module_tree = ["model", *InklingMMQModel.module_tree[2:]]


class _Inkling2TextBackbone(_TextBackbone):
    @property
    def _language_model(self):
        return self.model.model


class Inkling2TextQModel(_Inkling2TextBackbone, Inkling2QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    module_tree = ["model", *Inkling2QModel.module_tree[2:]]
    calibration_device_modules = ("model.token_embedding", "model.final_input")


class Inkling2LoopTextQModel(_Inkling2TextBackbone, Inkling2LoopQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    defuser_generic_experts = True
    module_tree = ["model", *Inkling2LoopQModel.module_tree[2:]]
    calibration_device_modules = ("model.token_embedding", "model.final_input", "model.message_input")


class MiniMaxM3VLTextQModel(_TextBackbone, MiniMaxM3VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", *MiniMaxM3VLGPTQ.module_tree[2:]]
    calibration_device_modules = ("model.token_embedding", "model.rotary_emb")
    defuser_generic_experts = True
