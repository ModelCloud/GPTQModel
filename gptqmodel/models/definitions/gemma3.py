# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import SimpleNamespace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY, move_to
from ...weight_loader.translate import CheckpointTranslator
from ..base import BaseQModel, outer_replay_key
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from . import LlamaQModel


_GEMMA3_REPLAY_MASK_MAPPING = outer_replay_key("attention_mask")


class Gemma3QModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.DENSE, caps.TRAIT.CAUSAL, caps.TRAIT.ROPE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("gemma3_text").merge(LlamaFusableConfig())

    shared_input_verified_model_types = frozenset({"gemma3_text"})

    # Gemma 3 keeps Gemma 2's MLP norms and adds per-head Q/K RMSNorm inside
    # attention. All four own checkpoint weights and stay unquantized, so they
    # are declared as excluded leaves of the tree.
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q:0:q:in=x",
                "k:0:k:in=x",
                "v:0:v:in=x",
                "q_norm:!",
                "k_norm:!",
                "out:1:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        },
    ]


class Gemma3ForConditionalGenerationGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX

    fusable = FusableConfig("gemma3").merge(Gemma3QModel.fusable)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    support_batch_quantize = False
    pre_lm_head_norm_module = "model.language_model.norm"

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    # Keep the standalone processor/tokenizer files required by Transformers 4.x
    # and vLLM releases that predate the consolidated Transformers 5 format.
    checkpoint_auxiliary_files = ("preprocessor_config.json", "processor_config.json", "tokenizer_config.json")
    warn_missing_checkpoint_auxiliary_files = False

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
        "model.language_model.norm",
        "model.vision_tower",
        "model.multi_modal_projector",
    )

    # ``Gemma3Model.forward`` hands the text decoder a ``full_attention`` /
    # ``sliding_attention`` mask dict built from ``token_type_ids`` so image
    # tokens attend bidirectionally inside each image block. The first-layer
    # hook only sees the tensor selected for layer 0, so replay keeps the whole
    # dict instead of rebuilding it without the image-block overlay.
    replay_outer_kwargs = ("attention_mask",)

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Use the model's HF conversion map when writing checkpoint keys."""
        return CheckpointTranslator.convert_checkpoint_key(name, cls.CHECKPOINT_MAP)

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Reverse the model's HF conversion map when loading checkpoint keys."""
        return CheckpointTranslator.convert_checkpoint_key(
            name,
            cls.CHECKPOINT_MAP,
            to_runtime=True,
        )

    def prepare_quantize_config_for_save(self, quantize_config) -> None:
        # Gemma 3's vision tower and projector remain in their source dtype.
        # Tell vLLM's GPTQ loader not to allocate quantized linear layers for them.
        dynamic = dict(quantize_config.dynamic or {})
        dynamic.setdefault(r"-:vision_tower\..*", {})
        dynamic.setdefault(r"-:multi_modal_projector\..*", {})
        quantize_config.dynamic = dynamic

    CHECKPOINT_MAP = (
        # Gemma 3 shells expose `model.vision_tower.*`, but checkpoint tensors
        # live under `vision_tower.vision_model.*`, so restore that missing hop first.
        SimpleNamespace(
            source_patterns=[r"^model\.vision_tower\.(?!vision_model\.)(.+)$"],
            target_patterns=[r"^vision_tower.vision_model.\1"],
            operations=[],
        ),
        SimpleNamespace(
            # Runtime `model.language_model.<rest>` <-> checkpoint
            # `language_model.model.<rest>`. Keep the explicit capture group so
            # both directions carry the suffix instead of relying on a prefix
            # replace (issue #4802).
            source_patterns=[r"^model\.language_model\.(.+)$"],
            target_patterns=[r"^language_model.model.\1"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"lm_head"],
            target_patterns=[r"^language_model.lm_head"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"model\.vision_tower"],
            target_patterns=[r"^vision_tower"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"model\.multi_modal_projector"],
            target_patterns=[r"^multi_modal_projector"],
            operations=[],
        ),
    )

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:q:in=x",
                "k:0:k:in=x",
                "v:0:v:in=x",
                "q_norm:!",
                "k_norm:!",
                "out:1:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        }
    ]

    lm_head_module = "model.lm_head"

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        mask_mapping = additional_inputs.pop(_GEMMA3_REPLAY_MASK_MAPPING, None)
        additional_inputs = super().prepare_layer_replay_kwargs(
            layer,
            layer_input,
            additional_inputs,
            target_device,
        )
        if not isinstance(mask_mapping, dict):
            return additional_inputs

        layer_types = self._declared_layer_types() or ()
        layer_type = self._resolve_layer_replay_type(layer, layer_types)
        mask = mask_mapping.get(layer_type) if layer_type is not None else None
        if mask is None:
            # Single-type stacks keep the layer-0 mask for every layer.
            mask = next(iter(mask_mapping.values()), None)
        if mask is not None:
            additional_inputs["attention_mask"] = move_to(mask, device=target_device)
        return additional_inputs
