# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
import copy

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen2_vl import BaseQwen2VLGPTQ


class Qwen2VLQModel(BaseQwen2VLGPTQ):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLConfigLoader",
        model_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLModelLoader",
        processor_class="gptqmodel.models.ports.qwen2_vl.Qwen2VLProcessorLoader",
        tokenizer_class="gptqmodel.models.ports.qwen2_vl.Qwen2Tokenizer",
    )
    fusable = FusableConfig("qwen2_vl").merge(LlamaFusableConfig())

    def load_processor(self):
        # BaseQModel already selected the native processor with the normalized
        # tokenizer. Conversation calibration must reuse that owned instance.
        return self.processor


class Qwen2VLTextQModel(Qwen2VLQModel):
    """Headless native `Qwen2VLTextModel` (`qwen2_vl_text`): decoder at the root, no vision tower."""

    module_tree = ["layers", "#", copy.deepcopy(BaseQwen2VLGPTQ.module_tree[-1])]
    pre_lm_head_norm_module = "norm"
    modality = [MODALITY.TEXT]
    require_load_processor = False

    # No vision tower to stage, and text calibration rows carry no pixels, so
    # the inherited `run_input_capture` always takes its plain-text path.
    pre_quantize_generate_hook_start = BaseQModel.pre_quantize_generate_hook_start
    pre_quantize_generate_hook_end = BaseQModel.pre_quantize_generate_hook_end
    prepare_dataset = BaseQModel.prepare_dataset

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
