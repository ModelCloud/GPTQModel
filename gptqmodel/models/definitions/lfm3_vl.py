# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from collections.abc import Mapping

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import BatchFeature, ProcessorMixin

from ...utils.model import MODALITY
from ..base import BaseQModel, generate_node_for_awq_scaling
from ..local import LocalModelLoader
from .lfm3 import LFM3QModel


class LFM3VLQModel(LFM3QModel):
    """LiquidAI LFM3-VL: LFM3 text decoder + LFM3 vision tower.

    Only the text decoder's linear projections are quantized.  The vision tower
    (patch embedding, gated depthwise convolutions, attention/MLP projections) and
    the multimodal projector stay in their checkpoint dtype, matching the way
    other VL definitions keep their vision encoders unquantized.

    Native Transformers converts the checkpoint's attention gate and vision
    patch/norm names. Definition-owned aliases select those exact native
    classes, independently of checkpoint auto_map and caller trust flags.
    """
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lfm3_vl.native.Lfm3VlConfig",
        model_class="gptqmodel.models.ports.lfm3_vl.native.Lfm3VlForConditionalGeneration",
        processor_class="gptqmodel.models.ports.lfm3_vl.native.Lfm3VlNativeProcessor",
        checkpoint_key_for_load=LFM3QModel.checkpoint_key_for_load,
    )

    pre_lm_head_norm_module = "model.language_model.embedding_norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "operator_norm": ("operator_norm:!",),
            "post_operator_norm": ("post_operator_norm:!:postnorm",),
            "conv": {
                "in_proj": ("in_proj:0:nosrc",),
                "out_proj": ("out_proj:1",),
                "conv": ("conv:!:nosrc",),
            },
            "self_attn": (
                "q:0",
                "q_norm:0:!",
                "k:0",
                "k_norm:0:!",
                "g_proj:!:nosrc",
                "v:0:nosrc",
                "out:1:nosrc",
            ),
            "ffn_norm": ("ffn_norm:!",),
            "post_ffn_norm": ("post_ffn_norm:!:postnorm",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    require_trust_remote_code = False
    layer_modules_strict = False

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
        "model.language_model.embedding_norm",
        "model.vision_tower",
        "model.multi_modal_projector",
    )

    def _language_model(self):
        return self.model.model.language_model

    def _text_config(self):
        return self.model.model.language_model.config

    # The declared side modules replace the text definition's own staging.
    pre_quantize_generate_hook_start = BaseQModel.pre_quantize_generate_hook_start

    def load_processor(self) -> ProcessorMixin:
        return self.loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )

    def begin_input_capture_example(self, example, batch_device):
        # Processor batches are a `BatchFeature` (a Mapping, not a dict). The
        # per-layer-type replay rebuild only reads a dict source; without it a
        # conv layer's AWQ replay received the attention grid instead of its
        # planar recurrent mask.
        if isinstance(example, Mapping) and not isinstance(example, dict):
            example = dict(example)
        super().begin_input_capture_example(example=example, batch_device=batch_device)

    # VL keeps the role-derived folds that LFM3's text variant omits.
    awq_fold_declarations = BaseQModel.awq_fold_declarations

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # The tree suppresses the generic out fold through the input norm.
        # Preserve VL's explicit value-to-output fold for equal-width heads:
        # a per-channel scale commutes with attention and the per-head gate
        # when each value head maps to exactly one attention head.
        nodes = BaseQModel.awq_get_modules_for_scaling(self, module, input_feat, module_kwargs)
        attn = getattr(module, "self_attn", None)
        inp = input_feat.get("self_attn.out")
        if attn is None or inp is None or not inp.numel() or attn.v.out_features != attn.out.in_features:
            return nodes

        kwargs = module_kwargs
        if isinstance(module_kwargs, dict):
            kwargs = {key: value for key, value in module_kwargs.items() if key != "_awq_feature_kwargs"}
        node, _ = generate_node_for_awq_scaling(
            inp=inp, prev_op=attn.v, module_kwargs=kwargs, nodes_size=len(nodes),
            subset=[attn.out], module2inspect=None,
        )
        node["_input_feature_name"] = "self_attn.out"
        nodes.append(node)
        return nodes

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        calib_data = super().prepare_dataset(calibration_dataset, batch_size=batch_size, **kwargs)
        for batch in calib_data:
            if isinstance(batch, BatchFeature):
                # Native patch embeddings consume the model dtype. BatchFeature
                # casts floating media tensors while preserving integer IDs.
                batch.to(dtype=self.model.dtype)
        return calib_data


__all__ = ["LFM3VLQModel"]
