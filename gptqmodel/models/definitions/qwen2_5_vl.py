# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen2_vl import BaseQwen2VLGPTQ


class Qwen2_5_VLQModel(BaseQwen2VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLConfigLoader",
        model_class="gptqmodel.models.ports.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLModelLoader",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )
    fusable = FusableConfig("qwen2_5_vl").merge(LlamaFusableConfig())


class Qwen2_5_VLTextQModel(Qwen2_5_VLQModel):
    """Headless native `Qwen2_5_VLTextModel` (`qwen2_5_vl_text`): decoder at the root, no vision tower."""
    TRAITS = frozenset()
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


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
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        # A requested tree written against the composite layout is rooted here.
        return tree[2:] if tree[:2] == ["model", "language_model"] else tree

    @classmethod
    def extract_layers_node(cls):
        return BaseQModel.extract_layers_node.__func__(cls)

    @classmethod
    def get_base_modules(cls, model):
        return [name for name, _ in model.named_children() if name != "layers"]

    def generate(self, inputs=None, **kwargs):
        raise NotImplementedError(
            "qwen2_5_vl_text is a native headless backbone and does not support generation; "
            "use qwen2_5_vl for conditional generation"
        )
