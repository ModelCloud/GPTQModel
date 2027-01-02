# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ovis2.5 community checkpoint format with explicit image and video markers."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..native.qwen3.configuration_qwen3 import Qwen3Config
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..rotary import VisionRotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
)
from ..runtime import initialization as init
from .configuration_ovis2_5 import Siglip2NavitConfig
from .vision_ovis2_5 import (
    PackedVisionEncoder,
    Siglip2Attn,
    Siglip2EncoderLayer,
    Siglip2VisionEmbeddings,
)


class Ovis2_5VisionConfig(ModelingConfig):
    model_type = "ovis2_5_vision"

    def __init__(self, hidden_size=1152, intermediate_size=4304, num_hidden_layers=27,
                 num_attention_heads=16, num_channels=3, patch_size=16, spatial_merge_size=2,
                 layer_types=None, hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6,
                 attention_dropout=0.0, image_size=512, window_size=112, temporal_patch_size=1,
                 vocab_size=65536, num_visual_indicator_tokens=4, initializer_range=0.02,
                 max_position_embeddings=1024, rope_parameters=None, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.layer_types = ["full_attention"] * num_hidden_layers if layer_types is None else list(layer_types)
        if len(self.layer_types) != num_hidden_layers or set(self.layer_types) - {"full_attention", "window_attention"}:
            raise ValueError("Ovis vision requires a full or window attention type per layer")
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.image_size = image_size
        self.window_size = window_size
        self.temporal_patch_size = temporal_patch_size
        self.vocab_size = vocab_size
        self.num_visual_indicator_tokens = num_visual_indicator_tokens
        self.initializer_range = initializer_range
        self.max_position_embeddings = max_position_embeddings
        self.rope_parameters = rope_parameters or {"rope_type": "axial", "rope_theta": 10000.0}

    def navit_config(self):
        return Siglip2NavitConfig(
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers, num_attention_heads=self.num_attention_heads,
            num_channels=self.num_channels, patch_size=self.patch_size, hidden_stride=self.spatial_merge_size,
            hidden_act=self.hidden_act, layer_norm_eps=self.layer_norm_eps, attention_dropout=self.attention_dropout,
            image_size=self.image_size, window_size=self.window_size, temporal_patch_size=self.temporal_patch_size,
            fullatt_block_indexes=[i for i, kind in enumerate(self.layer_types) if kind == "full_attention"],
        )


class Ovis2_5Config(ModelingConfig):
    model_type = "ovis2_5"
    sub_configs = {"text_config": Qwen3Config, "vision_config": Ovis2_5VisionConfig}

    def __init__(self, text_config=None, vision_config=None, image_token_id=151655, video_token_id=151656,
                 image_start_token_id=151670, image_end_token_id=151671, video_start_token_id=151672,
                 video_end_token_id=151673, tie_word_embeddings=False, **kwargs):
        # Original releases serialize the same tensors using the llm/vit schema.
        if "llm_config" in kwargs or "vit_config" in kwargs:
            if text_config is not None or vision_config is not None:
                raise ValueError("Ovis checkpoint mixes native and legacy tower configurations")
            text_config = kwargs.pop("llm_config")
            legacy = dict(kwargs.pop("vit_config"))
            legacy.pop("model_type", None)
            full = legacy.pop("fullatt_block_indexes", None)
            if full is not None:
                if isinstance(full, str):
                    full = [int(index) for index in full.split("|")]
                legacy["layer_types"] = ["full_attention" if i in full else "window_attention"
                                         for i in range(legacy["num_hidden_layers"])]
            legacy["spatial_merge_size"] = legacy.pop("hidden_stride", 2)
            legacy["vocab_size"] = kwargs.pop("visual_vocab_size", 65536)
            vision_config = legacy
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.text_config = text_config if isinstance(text_config, Qwen3Config) else Qwen3Config(**(text_config or {}))
        self.vision_config = vision_config if isinstance(vision_config, Ovis2_5VisionConfig) else Ovis2_5VisionConfig(**(vision_config or {}))
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id


class Ovis2_5ModelBase(NativeModelBase):
    config_class = Ovis2_5Config
    base_model_prefix = "model"
    attn_features = SDPA
    no_split_modules = ["Siglip2EncoderLayer", "Qwen3DecoderLayer"]
    input_modalities = ("text", "image", "video")


class Ovis2_5VisionModel(PackedVisionEncoder, Ovis2_5ModelBase):
    config_class = Ovis2_5VisionConfig
    main_input_name = "pixel_values"
    _can_record_outputs = {"hidden_states": Siglip2EncoderLayer, "attentions": OutputRecorder(Siglip2Attn, index=1)}

    def __init__(self, config):
        super().__init__(config)
        navit = config.navit_config()
        self.embeddings = Siglip2VisionEmbeddings(navit)
        self.layers = nn.ModuleList(Siglip2EncoderLayer(navit) for _ in range(navit.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = VisionRotaryEmbedding(config.hidden_size // config.attn_heads // 2,
                                              theta=config.rope_parameters["rope_theta"])
        self.fullatt_block_indexes = navit.fullatt_block_indexes
        self.patch_size = navit.patch_size
        self.hidden_stride = navit.hidden_stride
        self.window_size = navit.window_size
        self.spatial_merge_unit = navit.hidden_stride ** 2
        self.post_init()

    @property
    def rotary_pos_emb(self):
        return self.rotary_emb

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, VisionRotaryEmbedding):
            with torch.no_grad():
                idx = torch.arange(0, module.dim, 2, device=module.inv_freq.device).float()
                init.copy_(module.inv_freq, module.theta ** (-idx / module.dim))

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, grid_thw, output_attentions=False, return_raw_features=False, **kwargs):
        raw = self.encode_patches(self.embeddings(pixel_values, grid_thw), grid_thw, output_attentions=output_attentions)
        return BaseModelOutputWithPooling(last_hidden_state=self.final_layernorm(raw),
                                          pooler_output=raw if return_raw_features else None)


class VisualTokenProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        output = config.vocab - config.visual_indicator_tokens
        self.indicator_count = config.visual_indicator_tokens
        self.linear = nn.Linear(config.hidden_size * config.spatial_merge_size ** 2, output, bias=False)
        self.norm = nn.LayerNorm(output)

    def forward(self, x):
        logits = self.norm(self.linear(x.reshape(-1, self.linear.in_features)))
        return F.pad(F.softmax(logits, dim=-1, dtype=torch.float32).to(logits.dtype), (0, self.indicator_count))


class VisualProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.visual_tokenizer = VisualTokenProjector(config.vision_config)
        self.visual_embeddings_table = nn.Linear(config.vision_config.vocab, config.text_config.hidden_size, bias=False)

    def forward(self, x):
        return self.visual_embeddings_table(self.visual_tokenizer(x))


def merge_media(config, input_ids, embeds, embedding, media, visual_table):
    """Insert projected features and the four learned image/video boundaries."""
    def positions(token_id):
        if input_ids is not None:
            return input_ids == token_id
        return (embeds == embedding.weight[token_id]).all(-1)

    indicators = (config.image_start_token_id, config.image_end_token_id,
                  config.video_start_token_id, config.video_end_token_id)
    result = embeds
    for index, token_id in enumerate(indicators):
        result = torch.where(positions(token_id).unsqueeze(-1), visual_table[-4 + index].to(result), result)
    token_ids = {"image": config.image_token_id, "video": config.video_token_id}
    for kind, values in media.items():
        slots = positions(token_ids[kind])
        if slots.sum() != values.shape[0]:
            raise ValueError(f"Ovis {kind} features and placeholder counts differ")
        result = result.masked_scatter(slots.unsqueeze(-1), values.to(result))
    return result


class Ovis2_5Model(Ovis2_5ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = Ovis2_5VisionModel(config.vision_config)
        self.multi_modal_projector = VisualProjector(config)
        self.language_model = Qwen3Model(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def _features(self, pixels, grids, **kwargs):
        kwargs["return_dict"] = True
        output = self.vision_tower(pixels, grids, return_raw_features=True, **kwargs)
        sizes = (grids.prod(-1) // self.config.vision_config.spatial_merge_size ** 2).tolist()
        raw = output.pooler_output
        output.pooler_output = self.multi_modal_projector(raw).split(sizes)
        if output.hidden_states is None:
            output.hidden_states = (None,) * self.config.vision_config.layers_hidden + (raw,)
        return output

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        return self._features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self._features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, inputs_embeds=None, pixel_values=None, image_grid_thw=None,
                pixel_values_videos=None, video_grid_thw=None, mm_encoder_outputs=None,
                mm_token_type_ids=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        embedding = self.get_input_embeddings()
        embeds = embedding(input_ids) if inputs_embeds is None else inputs_embeds
        media = dict(mm_encoder_outputs or {})
        for kind, pixels, grids in (("image", pixel_values, image_grid_thw), ("video", pixel_values_videos, video_grid_thw)):
            if kind not in media and pixels is not None:
                media[kind] = self._features(pixels, grids)
        if media:
            embeds = merge_media(self.config, input_ids, embeds, embedding,
                                {kind: torch.cat(result.pooler_output) for kind, result in media.items()},
                                self.multi_modal_projector.visual_embeddings_table.weight.T)
        output = self.language_model(inputs_embeds=embeds, return_dict=True, **kwargs)
        return MultimodalBaseModelOutputWithPast(**output, image_outputs=media.get("image"), video_outputs=media.get("video"))


class Ovis2_5ForConditionalGeneration(Ovis2_5ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Ovis2_5Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    def prepare_inputs_for_generation(self, *args, is_first_iteration=False, **kwargs):
        result = super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and result.get("cache") is not None:
            for name in ("pixel_values", "pixel_values_videos", "mm_encoder_outputs"):
                result.pop(name, None)
        return result

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
                mm_encoder_outputs=None, labels=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, pixel_values=pixel_values,
                            image_grid_thw=image_grid_thw, pixel_values_videos=pixel_values_videos,
                            video_grid_thw=video_grid_thw, mm_encoder_outputs=mm_encoder_outputs,
                            return_dict=True, **kwargs)
        select = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, select, :])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs) if labels is not None else None
        return MultimodalCausalLMOutputWithPast(
            logits=logits, loss=loss, cache=output.cache, hidden_states=output.hidden_states,
            attentions=output.attentions, image_outputs=output.image_outputs, video_outputs=output.video_outputs,
        )
