# Copyright 2026 The SwissAI Initiative and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.apertus_image import ApertusImageTokenizer, image_codes
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD, CompileTraits
from gptqmodel_torch.llava import _ImageTokenDecoder
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.apertus.modeling_apertus import ApertusModel, ApertusModelBase
from ..runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    Cache,
    CausalLMOutputWithPast,
    GenerationMixin,
    ModelOutput,
    TransformersKwargs,
    Unpack,
    auto_docstring,
    can_return_tuple,
    slice_logits_to_keep,
    torch_compilable_check,
)
from ..runtime import initialization as init
from ..runtime.parallel_plan import ParallelPlan
from .configuration_apertus1p5 import Apertus1p5Config, Apertus1p5TextConfig, Apertus1p5VisionTokenizerConfig
from .modeling_wavtokenizer import WavTokenizerEncoderModel


def _audio_arguments(input_features, feature_attention_mask, input_values, padding_mask):
    if input_features is not None and input_values is not None:
        raise ValueError("Supply one audio waveform argument: input_values or input_features")
    if padding_mask is not None and feature_attention_mask is not None:
        raise ValueError("Supply one audio mask argument: padding_mask or feature_attention_mask")
    return (
        input_values if input_features is None else input_features,
        padding_mask if feature_attention_mask is None else feature_attention_mask,
    )


@auto_docstring
@dataclass
class Apertus1p5VisionTokenizerEncoderOutput(ModelOutput):
    r"""
    image_tokens (`torch.LongTensor` of shape `(batch_size, height // factor, width // factor)`):
        Discrete codebook indices in `[0, config.codebook_size)`, with one index per spatial cell.
        `height` and `width` are the input pixel dimensions and `factor` is `config.spatial_scale_factor`
        (16 by default). The indices have no language-vocabulary offset applied.
    """

    image_tokens: torch.LongTensor | None = None


@auto_docstring
@dataclass
class Apertus1p5VisionTokenizerModelOutput(BaseModelOutputWithPooling):
    r"""
    pooler_output (`tuple[torch.Tensor]`):
        One `(num_codes, hidden_size)` tensor of embedded image codes per input image.
    image_tokens (`list[torch.LongTensor]`):
        One grid of discrete codebook indices per input image, of shape `(height // factor, width // factor)`
        where `factor` is `config.spatial_scale_factor` (16 by default).
    """

    pooler_output: tuple[torch.Tensor] | None = None
    image_tokens: list[torch.LongTensor] | None = None


@auto_docstring
@dataclass
class Apertus1p5AudioTokenizerModelOutput(BaseModelOutputWithPooling):
    r"""
    pooler_output (`tuple[torch.Tensor]`):
        One `(num_codes, hidden_size)` tensor of embedded audio codes per input clip.
    audio_tokens (`list[torch.LongTensor]`):
        One 1D tensor of `ceil(length / hop)` discrete codebook indices per input clip.
    """

    pooler_output: tuple[torch.Tensor] | None = None
    audio_tokens: list[torch.LongTensor] | None = None


@auto_docstring
class Apertus1p5VisionTokenizerModelBase(TypedModelBase):
    config: Apertus1p5VisionTokenizerConfig
    config_class = Apertus1p5VisionTokenizerConfig
    base_model_prefix = "vision_tokenizer"
    input_modalities = ("image",)
    no_split_modules = ["_SpatialResidual", "_SpatialAttn"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Conv2d):
            init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.GroupNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            init.normal_(module.weight)


@auto_docstring(
    custom_intro="""
    Encode-only EMU3.5-derived vision tokenizer used by Apertus 1.5. It returns hard codebook indices; run it in
    `float32` for stable code assignment (Apertus 1.5 does this automatically).
    """
)
class Apertus1p5VisionTokenizerModel(Apertus1p5VisionTokenizerModelBase):
    main_input_name = "pixel_values"

    def __init__(self, config: Apertus1p5VisionTokenizerConfig):
        super().__init__(config)
        tokenizer = ApertusImageTokenizer(vars(config))
        self.encoder, self.quantize, self.quant_conv = tokenizer.encoder, tokenizer.quantize, tokenizer.quant_conv
        self.post_init()

    @auto_docstring(custom_intro="Tokenizes images into a grid of discrete codebook indices.")
    def encode(self, pixel_values: torch.Tensor) -> Apertus1p5VisionTokenizerEncoderOutput:
        r"""
        pixel_values (`torch.Tensor` of shape `(batch_size, channels, height, width)`):
            RGB images normalized to `[-1, 1]`.

        Returns:
            `Apertus1p5VisionTokenizerEncoderOutput`: Discrete image-code grids in `image_tokens`.
        """
        codes = image_codes(pixel_values, self.encoder, self.quant_conv, self.quantize)
        return Apertus1p5VisionTokenizerEncoderOutput(image_tokens=codes)


@auto_docstring
class Apertus1p5ModelBase(TypedModelBase):
    config: Apertus1p5Config
    config_class = Apertus1p5Config
    base_model_prefix = "model"
    input_modalities = ("image", "audio", "text")
    supports_gradient_checkpointing = True
    placement_skip_keys = ["cache"]
    attn_features = SDPA_FLEX | FLASH
    # per-image / per-audio-clip tokenizer loops are data-dependent control flow
    compile_traits = CompileTraits(fullgraph=False)
    no_split_modules = [
        "ApertusDecoderLayer",
        "_SpatialResidual",
        "_SpatialAttn",
    ]


# The text backbone is the native Transformers Apertus decoder (same math and state-dict keys); only
# the extended-vocabulary config type differs.
class Apertus1p5TextModelBase(ApertusModelBase):
    config: Apertus1p5TextConfig
    config_class = Apertus1p5TextConfig


class Apertus1p5TextModel(ApertusModel):
    config: Apertus1p5TextConfig
    config_class = Apertus1p5TextConfig


@auto_docstring
class Apertus1p5TextForCausalLM(Apertus1p5TextModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()
    config: Apertus1p5TextConfig
    input_modalities = ("text",)
    compile_traits = CompileTraits(fullgraph=True)
    _keys_to_ignore_on_load_unexpected = [r"^model\.vision_tokenizer\.", r"^model\.audio_tokenizer\."]

    def __init__(self, config: Apertus1p5TextConfig):
        config.validate_output_vocab_size()
        super().__init__(config)
        self.model = Apertus1p5TextModel(config)
        self.vocab = config.vocab
        # the LM head may be pruned to the text-only prefix of the vocabulary; input embeddings keep the
        # full vocabulary, and retained output ids equal their token ids
        self.lm_head = nn.Linear(config.hidden_size, config.output_vocab_size or config.vocab, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Target token ids. `-100` ignores a position; other values must be within the physical LM-head range.
            With a pruned head, mask multimodal/input-only ids with `-100`.

        Returns:
            [`~modeling_outputs.CausalLMOutputWithPast`] or `tuple(torch.Tensor)`:
                Logits use the physical LM-head width (`config.output_vocab_size` when set, otherwise
                `config.vocab`), with or without `labels`.
        """
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.lm_head.out_features, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


@auto_docstring
class Apertus1p5Model(Apertus1p5ModelBase):
    # code assignment is an argmax over codebook logits: half precision flips ~10% of image codes (bf16, 131k
    # codebook), so both tokenizers are kept in fp32 even when the model is loaded in fp16/bf16
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes",))

    strict_fp32_patterns = ["vision_tokenizer", "audio_tokenizer"]

    def __init__(self, config: Apertus1p5Config):
        super().__init__(config)
        self.language_model = Apertus1p5TextModel(config.text_config)
        self.vision_tokenizer = Apertus1p5VisionTokenizerModel(config.vision_config)
        self.audio_tokenizer = WavTokenizerEncoderModel(config.audio_config)
        self.post_init()

    def _encode_images(self, pixel_values: torch.Tensor, image_sizes: torch.LongTensor) -> list[torch.LongTensor]:
        """Crop batch padding and retain the raw code grid from each individually encoded image."""
        image_tokens = []
        for image, size in zip(pixel_values, image_sizes):
            image = image[None, :, : int(size[0]), : int(size[1])]
            image_tokens.append(self.vision_tokenizer.encode(image).image_tokens[0])
        return image_tokens

    def get_image_tokens(self, pixel_values: torch.Tensor, image_sizes: torch.LongTensor) -> torch.LongTensor:
        """
        Tokenizes each unpadded image and returns flattened shared-vocabulary ids.

        Args:
            pixel_values (`torch.Tensor` of shape `(num_images, num_channels, height, width)`):
                The tensors corresponding to the input images, padded to a common size.
            image_sizes (`torch.LongTensor` of shape `(num_images, 2)`):
                The true size of each image, being (height, width).

        Returns:
            `torch.LongTensor`: Image code ids offset by `config.image_token_offset`.
        """
        image_tokens = self._encode_images(pixel_values, image_sizes)
        return torch.cat([codes.flatten() for codes in image_tokens]) + self.config.image_token_offset

    @can_return_tuple
    @auto_docstring(custom_intro="Tokenizes images and embeds their discrete codes with the text embedding layer.")
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Apertus1p5VisionTokenizerModelOutput:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, num_channels, height, width)`):
            The tensors corresponding to the input images, padded to a common size.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`):
            The true size of each image, being (height, width).
        """
        image_tokens = self._encode_images(pixel_values, image_sizes)
        vocab_ids = torch.cat([codes.flatten() for codes in image_tokens]) + self.config.image_token_offset
        image_embeddings = self.get_input_embeddings()(vocab_ids)
        image_features = torch.split(image_embeddings, [codes.numel() for codes in image_tokens])
        return Apertus1p5VisionTokenizerModelOutput(image_tokens=image_tokens, pooler_output=image_features)

    def get_audio_tokens(self, input_features: torch.Tensor, feature_attention_mask: torch.Tensor) -> torch.LongTensor:
        """
        Tokenizes each unpadded audio clip and returns flattened shared-vocabulary ids.

        Args:
            input_features (`torch.Tensor` of shape `(num_clips, 1, max_length)`):
                Mono 24 kHz waveforms, padded to a common length.
            feature_attention_mask (`torch.Tensor` of shape `(num_clips, max_length)`):
                Mask with 1 for valid samples and 0 for padding, as returned by the feature extractor.

        Returns:
            `torch.LongTensor`: Audio code ids offset by `config.audio_token_offset`.
        """
        if input_features.dim() == 2:
            input_features = input_features.unsqueeze(1)
        audio_lengths = feature_attention_mask.sum(dim=-1)
        if (audio_lengths == 0).any():
            raise ValueError("`feature_attention_mask` marks an audio clip with zero valid samples.")
        # a 0 -> 1 transition along a row means the mask is not right-padded
        if (feature_attention_mask.long().diff(dim=-1) > 0).any():
            raise ValueError(
                "`feature_attention_mask` must be right-padded (valid samples first), as returned by the feature "
                "extractor."
            )
        vocab_ids_list = []
        for clip, length in zip(input_features, audio_lengths):
            clip = clip[None, :, : int(length)].to(self.audio_tokenizer.dtype)
            codes = self.audio_tokenizer.encode(clip, return_dict=True).audio_codes
            vocab_ids_list.append(codes.flatten() + self.config.audio_token_offset)
        return torch.cat(vocab_ids_list)

    def _get_audio_token_counts(self, feature_attention_mask: torch.Tensor) -> list[int]:
        """Number of audio codes per clip: one per started `hop_length` window of valid samples."""
        hop_length = self.audio_tokenizer.config.hop_length
        return ((feature_attention_mask.sum(dim=-1) + hop_length - 1) // hop_length).tolist()

    @can_return_tuple
    @auto_docstring(custom_intro="Tokenizes audio and embeds its discrete codes with the text embedding layer.")
    def get_audio_features(
        self,
        input_features: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        input_values: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Apertus1p5AudioTokenizerModelOutput:
        r"""
        input_features (`torch.Tensor` of shape `(num_clips, 1, max_length)`):
            Mono 24 kHz waveforms, padded to a common length.
        input_values (`torch.Tensor`, *optional*):
            Waveform input under the Transformers audio API, equivalent to `input_features`.
        padding_mask (`torch.Tensor`, *optional*):
            Sample mask for `input_values` with one for valid samples and zero for right padding.
        feature_attention_mask (`torch.Tensor` of shape `(num_clips, max_length)`):
            Mask with 1 for valid samples and 0 for padding, as returned by the feature extractor.
        """
        input_features, feature_attention_mask = _audio_arguments(
            input_features, feature_attention_mask, input_values, padding_mask
        )
        vocab_ids = self.get_audio_tokens(input_features, feature_attention_mask)
        split_sizes = self._get_audio_token_counts(feature_attention_mask)
        audio_embeddings = self.get_input_embeddings()(vocab_ids)
        audio_features = torch.split(audio_embeddings, split_sizes)
        audio_tokens = [ids - self.config.audio_token_offset for ids in torch.split(vocab_ids, split_sizes)]
        return Apertus1p5AudioTokenizerModelOutput(audio_tokens=audio_tokens, pooler_output=audio_features)

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
    ):
        """Build placeholder masks and verify that their lengths match the supplied media features."""
        if input_ids is None:
            embedder = self.get_input_embeddings()
            image_token_embed = embedder(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = (inputs_embeds == image_token_embed).all(-1)
            audio_token_embed = embedder(
                torch.full((), self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_audio_mask = (inputs_embeds == audio_token_embed).all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_audio_mask = input_ids == self.config.audio_token_id

        if image_features is not None:
            n_image_tokens = special_image_mask.sum()
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, "
                f"features: {image_features.shape[0]}",
            )
        if audio_features is not None:
            n_audio_tokens = special_audio_mask.sum()
            torch_compilable_check(
                n_audio_tokens * inputs_embeds.shape[-1] == audio_features.numel(),
                f"Audio features and audio tokens do not match, tokens: {n_audio_tokens}, "
                f"features: {audio_features.shape[0]}",
            )

        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        special_audio_mask = special_audio_mask.unsqueeze(-1).to(inputs_embeds.device)
        return special_image_mask, special_audio_mask

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        input_values: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, num_channels, max_height, max_width)`, *optional*):
            Processor-produced RGB image tensors, normalized to `[-1, 1]` and padded. Requires `image_sizes`;
            rows must follow expanded image-placeholder order.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            True `(height, width)` per image, required with `pixel_values` to remove batch padding.
        input_features (`torch.Tensor` of shape `(num_clips, 1, max_length)`, *optional*):
            Processor-produced mono 24 kHz waveforms, peak-normalized and padded. Requires
            `feature_attention_mask`; rows must follow expanded audio-placeholder order.
        input_values (`torch.Tensor`, *optional*):
            Waveform input under the Transformers audio API, equivalent to `input_features`.
        padding_mask (`torch.Tensor`, *optional*):
            Sample mask for `input_values` with one for valid samples and zero for right padding.
        feature_attention_mask (`torch.Tensor` of shape `(num_clips, max_length)`, *optional*):
            Right-padded mask with 1 for valid samples and 0 for padding, required with `input_features`.
        inputs_embeds (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Input embeddings instead of `input_ids`. With modality inputs, placeholder positions must contain
            their exact token embeddings so the model can detect them.
        mm_encoder_outputs (`dict[str, BaseModelOutputWithPooling]`, *optional*):
            Precomputed image features under the `"image"` key. Its `pooler_output` contains one
            `(num_image_tokens, hidden_size)` tensor per image, in placeholder order. Replaces `pixel_values`
            and `image_sizes`; audio still uses `input_features` and `feature_attention_mask`.
        """
        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")
        input_features, feature_attention_mask = _audio_arguments(
            input_features, feature_attention_mask, input_values, padding_mask
        )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(pixel_values, image_sizes, return_dict=True)

        image_features = None
        if mm_encoder_outputs.get("image") is not None:
            image_groups = mm_encoder_outputs["image"].pooler_output
            image_features = torch.cat(image_groups, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
        audio_features = None
        if input_features is not None:
            audio_groups = self.get_audio_features(
                input_features, feature_attention_mask, return_dict=True
            ).pooler_output
            audio_features = torch.cat(audio_groups, dim=0)

        if image_features is not None or audio_features is not None:
            special_image_mask, special_audio_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features, audio_features=audio_features
            )
            if image_features is not None:
                if inputs_embeds.size(0) > 1:
                    _ImageTokenDecoder.validate_media_groups(
                        special_image_mask.squeeze(-1), (group.size(0) for group in image_groups),
                        "Apertus image tokens must preserve complete groups per prompt",
                    )
                inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
            if audio_features is not None:
                if inputs_embeds.size(0) > 1:
                    _ImageTokenDecoder.validate_media_groups(
                        special_audio_mask.squeeze(-1), (group.size(0) for group in audio_groups),
                        "Apertus audio tokens must preserve complete groups per prompt",
                    )
                inputs_embeds = inputs_embeds.masked_scatter(special_audio_mask, audio_features)

        return self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


@auto_docstring
class Apertus1p5ForConditionalGeneration(Apertus1p5ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    output_modalities = ("text",)
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head(pipeline=False, fsdp=False)

    def __init__(self, config: Apertus1p5Config):
        config.validate_architecture()
        super().__init__(config)
        self.model = Apertus1p5Model(config)
        # the LM head may be pruned to the text-only prefix of the vocabulary (see Apertus1p5TextConfig)
        text_config = config.text_config
        self.lm_head = nn.Linear(
            text_config.hidden_size, text_config.output_vocab_size or text_config.vocab, bias=False
        )

        self.post_init()

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Apertus1p5VisionTokenizerModelOutput:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, num_channels, height, width)`):
            The tensors corresponding to the input images, padded to a common size.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`):
            The true size of each image, being (height, width).
        """
        return self.model.get_image_features(pixel_values, image_sizes, **kwargs)

    @auto_docstring
    def get_audio_features(
        self,
        input_features: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        input_values: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Apertus1p5AudioTokenizerModelOutput:
        r"""
        input_features (`torch.Tensor` of shape `(num_clips, 1, max_length)`):
            Mono 24 kHz waveforms, padded to a common length.
        input_values (`torch.Tensor`, *optional*):
            Waveform input under the Transformers audio API, equivalent to `input_features`.
        padding_mask (`torch.Tensor`, *optional*):
            Sample mask for `input_values` with one for valid samples and zero for right padding.
        feature_attention_mask (`torch.Tensor` of shape `(num_clips, max_length)`):
            Mask with 1 for valid samples and 0 for padding, as returned by the feature extractor.
        """
        return self.model.get_audio_features(input_features, feature_attention_mask, input_values, padding_mask, **kwargs)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        input_values: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | CausalLMOutputWithPast:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, num_channels, max_height, max_width)`, *optional*):
            Padded RGB images in `[-1, 1]`, in image-placeholder order. Requires `image_sizes`.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            Unpadded `(height, width)` per image, required with `pixel_values`.
        input_features (`torch.Tensor` of shape `(num_clips, 1, max_length)`, *optional*):
            Padded, peak-normalized mono 24 kHz waveforms in audio-placeholder order. Requires `feature_attention_mask`.
        input_values (`torch.Tensor`, *optional*):
            Waveform input under the Transformers audio API, equivalent to `input_features`.
        padding_mask (`torch.Tensor`, *optional*):
            Sample mask for `input_values` with one for valid samples and zero for right padding.
        feature_attention_mask (`torch.Tensor` of shape `(num_clips, max_length)`, *optional*):
            Audio sample mask: 1 for valid samples, 0 for right padding. Required with `input_features`.
        inputs_embeds (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Embeddings instead of `input_ids`. With media inputs, placeholders must retain their exact token embeddings.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Next-token labels in `[0, output_vocab_size)` (or `[0, text_config.vocab_size)` when unset).
            Use `-100` for input-only multimodal tokens and other ignored positions.
        mm_encoder_outputs (`dict[str, BaseModelOutputWithPooling]`, *optional*):
            Precomputed image features under the `"image"` key. Its `pooler_output` contains one
            `(num_image_tokens, hidden_size)` tensor per image, in placeholder order. Replaces `pixel_values`
            and `image_sizes`; audio still uses `input_features` and `feature_attention_mask`.

        Returns:
            [`~modeling_outputs.CausalLMOutputWithPast`] or `tuple(torch.Tensor)`:
                Logits have width `text_config.output_vocab_size`, or `text_config.vocab_size` when unset,
                with or without `labels`.
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            input_values=input_values,
            padding_mask=padding_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs[0]
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.lm_head.out_features, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor | None, dict[str, Any]]:
        """Expand audio clips by prompt; shared generation handles precomputed image features."""
        if "input_values" in model_kwargs or "padding_mask" in model_kwargs:
            model_kwargs["input_features"], model_kwargs["feature_attention_mask"] = _audio_arguments(
                model_kwargs.get("input_features"), model_kwargs.get("feature_attention_mask"),
                model_kwargs.pop("input_values", None), model_kwargs.pop("padding_mask", None),
            )
        if expand_size == 1 or model_kwargs.get("input_features") is None:
            return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **model_kwargs)

        inputs_embeds = model_kwargs.get("inputs_embeds")
        if inputs_embeds is not None:
            token_embed = self.get_input_embeddings()(
                torch.full((), self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            placeholder_mask = (inputs_embeds == token_embed).all(dim=-1)
        elif input_ids is not None:
            placeholder_mask = input_ids == self.config.audio_token_id
        else:
            raise ValueError("Either `input_ids` or `inputs_embeds` must be provided for multimodal expansion.")

        audio_token_counts = self.model._get_audio_token_counts(model_kwargs["feature_attention_mask"])
        audio_nums = []
        audio_idx = 0
        for expected_tokens in placeholder_mask.sum(dim=-1).tolist():
            sample_audio_idx = audio_idx
            actual_tokens = 0
            while actual_tokens < expected_tokens and audio_idx < len(audio_token_counts):
                actual_tokens += audio_token_counts[audio_idx]
                audio_idx += 1
            audio_nums.append(audio_idx - sample_audio_idx)

        # Keep flattened audio tensors out of the shared per-text-row expansion.
        audio_kwargs = {}
        for key in ("input_features", "feature_attention_mask"):
            value = model_kwargs.pop(key)
            repeats = (expand_size,) + (1,) * (value.ndim - 1)
            audio_kwargs[key] = torch.cat([group.repeat(repeats) for group in value.split(audio_nums)], dim=0)

        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size, is_encoder_decoder, input_ids, **model_kwargs
        )
        model_kwargs.update(audio_kwargs)
        return input_ids, model_kwargs


__all__ = [
    "Apertus1p5ForConditionalGeneration",
    "Apertus1p5ModelBase",
    "Apertus1p5TextForCausalLM",
    "Apertus1p5TextModel",
    "Apertus1p5TextModelBase",
    "Apertus1p5VisionTokenizerModel",
    "Apertus1p5VisionTokenizerModelBase",
    "Apertus1p5Model",
]
