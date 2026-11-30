# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import SimpleNamespace

import torch

from ...utils.model import get_module, get_module_name, move_to
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


# TODO FIXME: we currently do not support quantizing cross attention layer (pixel_values)
class MLlamaQModel(BaseQModel):
    awq_groups_from_tree_order = True

    # NativeForPreTraining resolves the vendored MllamaForConditionalGeneration for mllama.
    fusable = FusableConfig("mllama").merge(LlamaFusableConfig())

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForPreTraining",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )
    _cross_attention_decoder_layer = "MllamaCrossAttentionDecoderLayer"

    require_load_processor = True

    pre_lm_head_norm_module = "model.language_model.norm"
    # Current Transformers shells use `model.language_model.*`, while the
    # released Mllama checkpoints store those tensors under `language_model.model.*`.
    HF_CONVERSION_MAP_REVERSED = (
        SimpleNamespace(
            source_patterns=[r"model\.language_model"],
            target_patterns=[r"^language_model.model"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"lm_head"],
            target_patterns=[r"^language_model.lm_head"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"model\.vision_model"],
            target_patterns=[r"^vision_model"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"model\.multi_modal_projector"],
            target_patterns=[r"^multi_modal_projector"],
            operations=[],
        ),
    )

    module_tree = [
        [
            "model",
            "language_model",
            "layers",
            "#",
            {
                "input_layernorm": ("input_layernorm:!",),
                "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
                "post_attention_layernorm": ("post_attention_layernorm:!",),
                "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        ],
        [
            "language_model",
            "model",
            "layers",
            "#",
            {
                "input_layernorm": ("input_layernorm:!",),
                "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
                "post_attention_layernorm": ("post_attention_layernorm:!",),
                "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        ],
    ]

    @classmethod
    def _resolve_language_model(cls, model):
        for prefix in ("model.language_model", "language_model.model"):
            language_model = get_module(model, prefix)
            if language_model is not None:
                return language_model

        # Text-only `MllamaForCausalLM` exposes the decoder as `model.model`
        # (an `MllamaTextModel`) instead of either multimodal layout above.
        inner = getattr(model, "model", None)
        if inner is not None and getattr(inner, "layers", None) is not None:
            return inner

        raise AttributeError("Unable to resolve an Mllama language model layout.")

    @classmethod
    def _decoder_layer_context_for_module_name(cls, model, module_name: str):
        for layers_node in cls.extract_layers_node():
            prefix = f"{layers_node}."
            if not module_name.startswith(prefix):
                continue

            layer_index = module_name[len(prefix):].split(".", 1)[0]
            if layer_index.isdigit():
                layer_name = f"{layers_node}.{layer_index}"
                return get_module(model, layer_name), layer_name, int(layer_index)

        return None, "", None

    @classmethod
    def _is_cross_attention_decoder_layer(cls, layer):
        return (
            layer is not None
            and layer.__class__.__name__.lower() == cls._cross_attention_decoder_layer.lower()
        )

    @classmethod
    def should_quantize_layer(cls, layer, layer_name, layer_index, quantize_config):
        # Mllama cross-attention decoder layers consume vision features. They are
        # not quantized today, so their child modules must also stay dense when
        # loading or re-saving a quantized checkpoint.
        if cls._is_cross_attention_decoder_layer(layer):
            return False

        return super().should_quantize_layer(layer, layer_name, layer_index, quantize_config)

    @classmethod
    def should_quantize_module(cls, model, module_name, module, quantize_config):
        decoder_layer, layer_name, layer_index = cls._decoder_layer_context_for_module_name(model, module_name)
        if decoder_layer is not None:
            return cls.should_quantize_layer(decoder_layer, layer_name, layer_index, quantize_config)

        return super().should_quantize_module(model, module_name, module, quantize_config)

    def _core_language_model(self):
        return self._resolve_language_model(self.model)

    def calibration_device_module_paths(self):
        language_model = self._core_language_model()
        prefix = get_module_name(self.model, language_model)
        return tuple(
            f"{prefix}.{name}"
            for name in ("embed_tokens", "rotary_emb")
            if getattr(language_model, name, None) is not None
        )

    @staticmethod
    def _prepare_first_layer_attention_mask(
        attention_mask,
        *,
        text_config,
        inputs_embeds,
        past_key_values,
        position_ids,
    ):
        if attention_mask is None or not torch.is_tensor(attention_mask):
            return attention_mask

        if attention_mask.ndim > 2:
            return attention_mask

        if bool(attention_mask.to(dtype=torch.bool).all().item()):
            return None

        # Mllama's text model builds the 4-D causal mask itself; the capture
        # path must do the same or the raw `[B, S]` long padding mask reaches
        # the decoder layer and batch_size > 1 calibration fails.
        from transformers.masking_utils import create_causal_mask

        attention_mask = move_to(attention_mask, device=inputs_embeds.device)
        if torch.is_tensor(position_ids):
            position_ids = move_to(position_ids, device=inputs_embeds.device)
        return create_causal_mask(
            config=text_config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

    def run_input_capture(self, example, use_cache: bool, data_device):
        input_ids = example.get("input_ids")
        if input_ids is None:
            return super().run_input_capture(example, use_cache=use_cache, data_device=data_device)

        language_model = self._core_language_model()
        attention_mask = example.get("attention_mask")
        position_ids = example.get("position_ids")
        past_key_values = example.get("past_key_values")

        embedding_weight = getattr(language_model.embed_tokens, "weight", None)
        if torch.is_tensor(embedding_weight) and input_ids.device != embedding_weight.device:
            input_ids = input_ids.to(device=embedding_weight.device)

        # Input capture only needs the tensors entering the first decoder layer.
        # Calling it directly avoids the multimodal wrapper's mask construction
        # path, which can inspect meta tensors during lazy quantization.
        inputs_embeds = language_model.embed_tokens(input_ids)
        if getattr(inputs_embeds, "is_meta", False):
            raise RuntimeError("Mllama input capture produced meta inputs_embeds after materializing embed_tokens.")

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.device != inputs_embeds.device:
            position_ids = position_ids.to(device=inputs_embeds.device)

        position_embeddings = language_model.rotary_emb(inputs_embeds, position_ids=position_ids)
        first_layer_attention_mask = self._prepare_first_layer_attention_mask(
            attention_mask,
            text_config=language_model.config,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        return language_model.layers[0](
            inputs_embeds,
            attention_mask=first_layer_attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
        )


class MLlamaTextQModel(MLlamaQModel):
    fusable = FusableConfig("mllama_text_model").merge(MLlamaQModel.fusable)

    # Transformers' causal-LM table has no `mllama_text_model` entry; bind the
    # vendored text-only head directly.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.mllama.configuration_mllama.MllamaTextConfig",
        model_class="gptqmodel.models.ports.native.mllama.modeling_mllama.MllamaForCausalLM",
    )

    require_load_processor = False

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]


__all__ = ["MLlamaQModel", "MLlamaTextQModel"]
