# SPDX-License-Identifier: Apache-2.0
import torch

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY, move_to
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from .glm_shared_indexer import GlmSharedIndexerAwqReplayMixin


class HYV4VLQModel(GlmSharedIndexerAwqReplayMixin, BaseQModel):
    """Quantize the language decoder, preserving the visual encoder and four-stream residual controls."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.hy_v4_vl.HYV4VLConfig",
        model_class="gptqmodel.models.ports.hy_v4_vl.HYV4VLForConditionalGeneration",
        processor_class="gptqmodel.models.ports.hy_v4_vl.processing.HYV4VLProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    defuser_generic_experts = True
    conversation_calibration = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    dynamic_expert_index = "n_routed_experts"
    layer_modules_strict = False
    rotary_embedding = "model.language_model.rotary_emb"
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.vision_tower",
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
        "model.language_model.hc_head",
    )
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    # Plain weight quantization: the learned stream mixture and sigmoid gate are not scale-fold sources.
    awq_hand_declared_folds = True
    out_of_model_tensors = {"prefixes": ["model.dfly", "model.mtp"]}

    # The released Tencent index stores the stream controls under a different
    # nesting order from the HF original-format serializer.
    lazy_checkpoint_aliases = (
        (
            r"^model\.language_model\.layers\.(\d+)\.attn_hc\.(fn|scale|base)$",
            r"model.layers.\1.hc_attn_layer.hc_pre.hc_\2",
        ),
        (
            r"^model\.language_model\.layers\.(\d+)\.ffn_hc\.(fn|scale|base)$",
            r"model.layers.\1.hc_mlp_layer.hc_pre.hc_\2",
        ),
        (r"^model\.language_model\.hc_head\.hc_(fn|scale|base)$", r"model.hc_head.hc_head_\1"),
    )

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "attn_hc": ("attn_hc:!:nosrc",),
            "ffn_hc": ("ffn_hc:!:nosrc",),
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
            "self_attn": (
                "q_a_layernorm:!:nosrc",
                "kv_a_layernorm:!:nosrc",
                "sinks:!",
                "indexer.k_norm:!",
                "indexer.weights_proj:!",
                "q_a_proj:0:nosrc",
                "kv_a_proj_with_mqa:0:nosrc",
                "gate:0:nosrc",
                "indexer.wk:0:nosrc",
                "q_b_proj:1:nosrc",
                "kv_b_proj:1:nosrc",
                "indexer.wq_b:1:nosrc",
                "out:2:nosrc",
            ),
            "mlp:moe": {
                "": ("gate:0:nosrc", "up:0:nosrc", "down:1:nosrc"),
                "router": ("router:!:nosrc",),
                "experts": {"#": ("gate:0:nosrc", "up:0:nosrc", "down:1:nosrc")},
                "shared_experts": ("gate:0:nosrc", "up:0:nosrc", "down:1:nosrc"),
            },
        },
    ]

    @classmethod
    def after_defuser_conversion(cls, model):
        from ..ports.hy_v4_vl.modeling import _RoutedExperts

        for module in model.modules():
            if isinstance(module, _RoutedExperts) and "0" in module._modules:
                module.forward = module._forward_routed

    def awq_fold_declarations(self, layer):
        return ()

    def update_layer_replay_kwargs_from_output(self, layer, layer_output, layer_input_kwargs, target_device):
        layer_input_kwargs["prev_topk_indices"] = move_to(layer_output[1], device=target_device)
        return layer_input_kwargs

    decoder_path = "model.language_model"

    def lm_head_pre_quantize_generate_hook(self, inputs):
        model = self.model.get_submodule(self.decoder_path)
        with torch.inference_mode():
            for batch in inputs:
                for i, x in enumerate(batch):
                    if isinstance(x, torch.Tensor):
                        batch[i] = model.norm(model.hc_head(x.to(model.norm.weight.device))).to(x.device)
        return inputs
