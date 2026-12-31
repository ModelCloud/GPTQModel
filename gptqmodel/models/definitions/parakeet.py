# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the FastConformer encoder used by published Parakeet checkpoints."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader


def _loader(config, model):
    native = "gptqmodel.models.ports.native.parakeet"
    return LocalModelLoader(
        config_class=f"{native}.configuration_parakeet.{config}",
        model_class=f"{native}.modeling_parakeet.{model}",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        checkpoint_key_for_load=canonicalize_checkpoint_key,
    )


class ParakeetCTCQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = _loader("ParakeetCTCConfig", "ParakeetForCTC")
    require_load_processor = True
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    lm_head = "ctc_head"
    checkpoint_key_for_load = staticmethod(canonicalize_checkpoint_key)
    checkpoint_key_for_lazy_load = canonicalize_checkpoint_key
    module_tree = ["encoder", "layers", "#", {
        "norm_feed_forward1:!": (),
        "feed_forward1": ("linear1:0:up", "linear2:1:down"),
        "norm_self_att:!": (),
        "self_attn:!": ("q:2", "k:2", "v:2", "out:3", "relative_k_proj:!"),
        "norm_conv:!": (),
        "conv:!": ("pointwise_conv1:!", "depthwise_conv:!", "norm:!", "pointwise_conv2:!"),
        "norm_feed_forward2:!": (),
        "feed_forward2": ("linear1:4:up", "linear2:5:down"),
        "norm_out:!": (),
    }]

    @classmethod
    def get_base_modules(cls, model):
        head_modules = [name for name, _ in model.named_children() if name != "encoder"]
        return [*super().get_base_modules(model), *head_modules]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.encoder(example["input_features"], attention_mask=example.get("attention_mask"))

    def awq_fold_declarations(self, layer):
        return []


class ParakeetRNNTQModel(ParakeetCTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = _loader("ParakeetRNNTConfig", "ParakeetForRNNT")
    lm_head = "joint.head"


class ParakeetTDTQModel(ParakeetRNNTQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = _loader("ParakeetTDTConfig", "ParakeetForTDT")
