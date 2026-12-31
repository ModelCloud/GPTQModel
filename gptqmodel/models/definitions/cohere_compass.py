# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from typing import Dict

import torch

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import ProcessorMixin, create_causal_mask, create_sliding_window_causal_mask

from ...utils.device import get_device
from ...utils.model import MODALITY, get_module_by_name_prefix, move_to, nested_move_to
from ..base import BaseQModel, outer_replay_key
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_RAW_ATTN_MASK = outer_replay_key("attention_mask")
_POSITION_IDS_BATCH_FIRST = outer_replay_key("position_ids")
_DEEPSTACK_VISUAL_MASK = outer_replay_key("visual_pos_masks")
_DEEPSTACK_VISUAL_EMBEDS = outer_replay_key("deepstack_visual_embeds")
_MISSING = object()


class CohereCompassQModel(BaseQModel):
    """Cohere Compass VLM adapter used by North Micro Vision.

    The vision tower stays in its native dtype. Quantization targets the text
    decoder, whose attention and MLP consume the same normalized layer input.
    """
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("cohere_compass").merge(LlamaFusableConfig())


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    require_trust_remote_code = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    # Cohere Compass uses GQA, so out does not match v's output shape.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]
    awq_preserve_explicit_position_embeddings = True

    # Decoder forward order is:
    #   normalized = input_layernorm(hidden_states)
    #   hidden_states + self_attn(normalized) + mlp(normalized)
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:q:in=normalized", "k:0:k:in=normalized", "v:0:v:in=normalized", "out:1:nosrc"),
            "mlp": ("gate:0:gate:in=normalized", "up:0:up:in=normalized", "down:1:down"),
        },
    ]

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.visual",
    )

    # State owned by the outer text loop: the masks and positions replay
    # rebuilds per layer type, and the DeepStack residual inputs.
    replay_outer_kwargs = ("attention_mask", "position_ids", "visual_pos_masks", "deepstack_visual_embeds")

    @staticmethod
    def _layer_type(layer, text_config):
        self_attn = getattr(layer, "self_attn", None)
        layer_index = getattr(self_attn, "layer_idx", None)
        layer_types = getattr(text_config, "layer_types", ())
        if layer_index is None or not 0 <= layer_index < len(layer_types):
            return None
        return layer_types[layer_index]

    @staticmethod
    def _position_ids_for_replay(position_ids_batch_first, hidden_states, target_device):
        batch_size = hidden_states.shape[0] if hidden_states.dim() >= 3 else 1
        seq_len = hidden_states.shape[1] if hidden_states.dim() >= 3 else hidden_states.shape[0]

        if position_ids_batch_first is None:
            position_ids = torch.arange(seq_len, device=target_device, dtype=torch.long)
            position_ids = position_ids.view(1, 1, -1).expand(4, batch_size, -1)
        else:
            position_ids = move_to(position_ids_batch_first, device=target_device)
            if position_ids.ndim == 3:
                position_ids = position_ids.transpose(0, 1)
            elif position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            return position_ids[0], position_ids[1:]
        return None, position_ids

    def _prepare_layer_forward_kwargs(
        self,
        layer,
        layer_input,
        module_kwargs: Dict,
        target_device,
    ) -> Dict:
        """Rebuild kwargs normally selected by Cohere's outer sliding/full decoder loop."""

        prepared_kwargs = dict(module_kwargs)
        raw_attention_mask = prepared_kwargs.pop(_RAW_ATTN_MASK, _MISSING)
        position_ids_batch_first = prepared_kwargs.pop(_POSITION_IDS_BATCH_FIRST, _MISSING)
        prepared_kwargs.pop(_DEEPSTACK_VISUAL_MASK, None)
        prepared_kwargs.pop(_DEEPSTACK_VISUAL_EMBEDS, None)

        text_config = getattr(self.model.config, "text_config", self.model.config)
        layer_type = self._layer_type(layer, text_config)
        if layer_type is None:
            return prepared_kwargs

        rope_parameters = getattr(text_config, "rope_parameters", {})
        if layer_type in rope_parameters and rope_parameters[layer_type] is None:
            prepared_kwargs["position_embeddings"] = None

        if not layer_input or not torch.is_tensor(layer_input[0]):
            return prepared_kwargs

        hidden_states = layer_input[0]
        target_device = torch.device(target_device)
        text_position_ids = None
        rotary_position_ids = None
        if position_ids_batch_first is not _MISSING:
            text_position_ids, rotary_position_ids = self._position_ids_for_replay(
                position_ids_batch_first,
                hidden_states,
                target_device,
            )

            if (
                layer_type in rope_parameters
                and rope_parameters[layer_type] is not None
                and rotary_position_ids is not None
            ):
                rotary, _ = get_module_by_name_prefix(self.model, [self.rotary_embedding])
                if rotary is not None:
                    rotary_device = get_device(rotary)
                    rotary_input = torch.empty(1, device=rotary_device, dtype=hidden_states.dtype)
                    rotary_position_ids = move_to(rotary_position_ids, device=rotary_device)
                    prepared_kwargs["position_embeddings"] = nested_move_to(
                        rotary(rotary_input, rotary_position_ids, layer_type),
                        device=target_device,
                    )

        if raw_attention_mask is not _MISSING:
            if isinstance(raw_attention_mask, dict):
                prepared_kwargs["attention_mask"] = nested_move_to(
                    raw_attention_mask[layer_type],
                    device=target_device,
                )
            else:
                raw_attention_mask = nested_move_to(raw_attention_mask, device=target_device)
                mask_builder = (
                    create_sliding_window_causal_mask
                    if layer_type == "sliding_attention"
                    else create_causal_mask
                )
                prepared_kwargs["attention_mask"] = mask_builder(
                    config=text_config,
                    inputs_embeds=hidden_states,
                    attention_mask=raw_attention_mask,
                    cache=None,
                    position_ids=text_position_ids,
                )

        return prepared_kwargs

    def _resolve_layer_type_replay_rotary(self):
        # Cohere builds rotary embeddings from three-axis positions only on the
        # layer types with RoPE. _prepare_layer_forward_kwargs handles both cases.
        return None

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        """Keep isolated decoder replay aligned with Cohere's outer text loop."""

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer,
            layer_input,
            additional_inputs,
            target_device,
        )
        return self._prepare_layer_forward_kwargs(layer, layer_input, additional_inputs, target_device)

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        """Cache the 3-D multimodal position ids batch-first, so cached batches concatenate on dim 0."""

        layer_input_kwargs = super().capture_first_layer_input_kwargs(
            args,
            kwargs,
            batch_device,
            layer_input_kwargs,
        )
        position_ids = layer_input_kwargs[_POSITION_IDS_BATCH_FIRST]
        if torch.is_tensor(position_ids) and position_ids.ndim == 3:
            layer_input_kwargs[_POSITION_IDS_BATCH_FIRST] = position_ids.transpose(0, 1)
        return layer_input_kwargs

    def update_layer_replay_kwargs_from_output(self, layer, layer_output, layer_input_kwargs, target_device):
        """Apply the DeepStack residual that the outer text loop adds after early decoder layers."""

        del target_device
        visual_pos_masks = layer_input_kwargs.get(_DEEPSTACK_VISUAL_MASK)
        deepstack_visual_embeds = layer_input_kwargs.get(_DEEPSTACK_VISUAL_EMBEDS)
        layer_index = getattr(getattr(layer, "self_attn", None), "layer_idx", None)
        if (
            visual_pos_masks is None
            or deepstack_visual_embeds is None
            or layer_index is None
            or not 0 <= layer_index < len(deepstack_visual_embeds)
        ):
            return layer_input_kwargs

        primary_output = layer_output[0] if isinstance(layer_output, tuple) else layer_output
        if not torch.is_tensor(primary_output):
            return layer_input_kwargs

        updated_output = self._outer_replay_module()._deepstack_process(
            primary_output,
            visual_pos_masks,
            deepstack_visual_embeds[layer_index],
        )
        primary_output.copy_(updated_output)
        return layer_input_kwargs

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        """Apply the same outer-loop kwargs to AWQ attention replays."""

        fallback_input = next(
            (value for value in input_feat.values() if torch.is_tensor(value) and value.numel() > 0),
            None,
        )
        layer_input = [fallback_input] if fallback_input is not None else []
        target_device = fallback_input.device if fallback_input is not None else get_device(module)
        prepared_kwargs = self._prepare_layer_forward_kwargs(
            module,
            layer_input,
            module_kwargs,
            target_device,
        )
        feature_kwargs = prepared_kwargs.get("_awq_feature_kwargs")
        if isinstance(feature_kwargs, dict):
            prepared_feature_kwargs = {}
            for name, kwargs in feature_kwargs.items():
                if not isinstance(kwargs, dict):
                    prepared_feature_kwargs[name] = kwargs
                    continue

                feature_input = input_feat.get(name, fallback_input)
                feature_layer_input = [feature_input] if feature_input is not None else []
                feature_device = feature_input.device if feature_input is not None else target_device
                prepared_feature_kwargs[name] = self._prepare_layer_forward_kwargs(
                    module,
                    feature_layer_input,
                    kwargs,
                    feature_device,
                )
            prepared_kwargs["_awq_feature_kwargs"] = prepared_feature_kwargs
        return super().awq_get_modules_for_scaling(module, input_feat, prepared_kwargs)

    def load_processor(self) -> ProcessorMixin:
        return self.__dict__.get("processor") or type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )


__all__ = ["CohereCompassQModel"]
