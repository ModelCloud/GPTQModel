# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
import copy
from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen2_vl import BaseQwen2VLGPTQ


class Qwen2VLQModel(BaseQwen2VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    vision_checkpoint_mlp_leaves = {"up": "fc1", "down": "fc2"}

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLConfigLoader",
        model_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLModelLoader",
        processor_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLProcessorLoader",
        tokenizer_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLTokenizer",
    )
    fusable = FusableConfig("qwen2_vl").merge(LlamaFusableConfig())


class Qwen2VLTextQModel(Qwen2VLQModel):
    """Headless native `Qwen2VLTextModel` (`qwen2_vl_text`): decoder at the root, no vision tower."""
    TRAITS = frozenset()
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    loader = replace(Qwen2VLQModel.loader, tokenizer_class="gptqmodel.models.ports.qwen2_vl.Qwen2Tokenizer")

    module_tree = ["layers", "#", copy.deepcopy(BaseQwen2VLGPTQ.module_tree[-1])]
    pre_lm_head_norm_module = "norm"
    modality = [MODALITY.TEXT]
    require_load_processor = False

    # No vision tower to stage, and text calibration rows carry no pixels, so
    # the inherited `run_input_capture` always takes its plain-text path.
    calibration_device_module_paths = BaseQModel.calibration_device_module_paths
    conversation_calibration = False

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        # The headless tree is fixed; a requested `module_tree` is not applied.
        return copy.deepcopy(cls.module_tree)

    @classmethod
    def extract_layers_node(cls):
        return BaseQModel.extract_layers_node.__func__(cls)

    @classmethod
    def get_base_modules(cls, model):
        return [name for name, _ in model.named_children() if name != "layers"]

    def generate(self, inputs=None, **kwargs):
        raise NotImplementedError(
            "qwen2_vl_text is the native headless Qwen2VLTextModel for feature extraction; "
            "generation requires a qwen2_vl conditional-generation checkpoint with its trained LM head."
        )
