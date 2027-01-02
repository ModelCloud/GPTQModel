# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from math import prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
    torch_compilable_check,
)
from ..auto import NativeModel, NativeModelBase
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenGeneration
from ..siglip.modeling_siglip import SiglipAttn, SiglipEncoderLayer, SiglipMLP
from .configuration_minicpmv4_6 import MiniCPMV4_6Config, MiniCPMV4_6VisionConfig


class MiniCPMV4_6VisionEmbeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        patch = _pair(c.patch_size)
        self.grid = tuple(s // p for s, p in zip(_pair(c.image_size), patch))
        self.patch_embedding = nn.Conv2d(c.channels, c.hidden_size, patch, stride=patch, padding="valid")
        self.position_embedding = nn.Embedding(prod(self.grid), c.hidden_size)

    def forward(self, pixel_values, target_sizes=None, **kwargs):
        # Quantized checkpoints keep the vision tower in the checkpoint dtype while
        # the processor may hand over float32 pixels; cast before the conv so the
        # CUDA kernel sees matching input and weight dtypes.
        patches = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        if target_sizes is None:
            target_sizes = torch.tensor([patches.shape[-2:]], device=patches.device)
        indices = []
        for h, w in target_sizes.tolist():
            rows = torch.arange(h, device=patches.device) * self.grid[0] // h
            cols = torch.arange(w, device=patches.device) * self.grid[1] // w
            indices.append((rows[:, None] * self.grid[1] + cols).flatten())
        return patches.flatten(2).transpose(1, 2) + self.position_embedding(torch.cat(indices))


class MiniCPMV4_6VisionAttn(SiglipAttn):
    def forward(self, hidden_states, attention_mask=None, cu_seqlens=None, max_seqlen=None, **kwargs):
        if cu_seqlens is None:
            return super().forward(hidden_states, attention_mask, **kwargs)
        pieces = hidden_states.split(cu_seqlens.diff().tolist(), dim=1)
        outputs = [super(MiniCPMV4_6VisionAttn, self).forward(piece, None, **kwargs)[0] for piece in pieces]
        return torch.cat(outputs, dim=1), None


class MiniCPMV4_6VisionMLP(SiglipMLP):
    pass


class MiniCPMV4_6VisionEncoderLayer(SiglipEncoderLayer):
    attn_class = MiniCPMV4_6VisionAttn
    mlp_type = MiniCPMV4_6VisionMLP


class MiniCPMV4_6VisionEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.ModuleList(MiniCPMV4_6VisionEncoderLayer(c) for _ in range(c.layers_hidden))

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=inputs_embeds)


def _windows(grid, window):
    h, w = grid.shape[:2]
    kh, kw = window
    return grid.reshape(h // kh, kh, w // kw, kw, -1).permute(0, 2, 1, 3, 4).reshape(h * w // (kh * kw), -1)


class MiniCPMV4_6ViTWindowAttnMerger(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.window = c.window_kernel_size
        self.self_attn = MiniCPMV4_6VisionAttn(c)
        self.input_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.pre_norm = nn.LayerNorm(c.window_hidden_size, eps=c.layer_norm_eps)
        self.linear_1 = nn.Linear(c.window_hidden_size, c.window_intermediate_size)
        self.act = ACT2FN[c.hidden_act]
        self.linear_2 = nn.Linear(c.window_intermediate_size, c.hidden_size)

    def get_window_index(self, target_sizes, kwargs=None):
        indices = []
        offset = 0
        for h, w in target_sizes.tolist():
            grid = torch.arange(offset, offset + h * w, device=target_sizes.device).reshape(h, w)
            indices.append(_windows(grid, self.window).flatten())
            offset += h * w
        size = prod(self.window)
        cu = torch.arange(0, offset + 1, size, device=target_sizes.device, dtype=torch.int32)
        return torch.cat(indices), cu, size

    def forward(self, hidden_states, target_sizes, **kwargs):
        order, offsets, size = self.get_window_index(target_sizes)
        x = hidden_states[:, order]
        x = x + self.self_attn(self.input_layernorm(x), cu_seqlens=offsets, max_seqlen=size, **kwargs)[0]
        grouped = x.reshape(-1, size * x.size(-1))
        projected = self.linear_2(self.act(self.linear_1(self.pre_norm(grouped))))
        return projected[None] + x.reshape(1, -1, size, x.size(-1)).mean(2)


class MiniCPMV4_6VisionModelBase(NativeModelBase):
    config_class = MiniCPMV4_6VisionConfig
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    attn_features = SDPA

    @classmethod
    def _can_set_attn_implementation(cls):
        return True


class MiniCPMV4_6VisionModel(MiniCPMV4_6VisionModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = MiniCPMV4_6VisionEmbeddings(config)
        self.encoder = MiniCPMV4_6VisionEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.vit_merger = MiniCPMV4_6ViTWindowAttnMerger(config)
        self.post_init()

    def get_downsampled_inputs(self, target_sizes, max_seqlens, device, **kwargs):
        sizes = target_sizes // target_sizes.new_tensor(self.config.window_kernel_size)
        offsets = F.pad(sizes.prod(-1).cumsum(0), (1, 0)).to(device=device, dtype=torch.int32)
        return {"attention_mask": None, "cu_seqlens": offsets, "max_seqlen": max_seqlens}, sizes, offsets

    @can_return_tuple
    def forward(self, pixel_values, target_sizes=None, use_vit_merger=True, **kwargs):
        x = self.embeddings(pixel_values, target_sizes)
        if target_sizes is None:
            target_sizes = torch.tensor([[1, x.size(1)]], device=x.device)
        sizes = target_sizes
        offsets = F.pad(sizes.prod(-1).cumsum(0), (1, 0)).to(torch.int32)
        options = {"attention_mask": None, "cu_seqlens": offsets, "max_seqlen": None}
        history = [x] if kwargs.get("output_hidden_states", self.config.output_hidden_states) else None
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, **options, **kwargs)
            if history is not None:
                history.append(x)
            if use_vit_merger and i == self.config.insert_layer_id:
                x = self.vit_merger(x, sizes, **kwargs)
                options, sizes, _ = self.get_downsampled_inputs(sizes, None, x.device)
        return BaseModelOutputWithPooling(
            last_hidden_state=self.final_layernorm(x),
            hidden_states=None if history is None else tuple(history),
            attentions=() if kwargs.get("output_attentions", self.config.output_attentions) else None,
        )


class MiniCPMV4_6DownsampleMLP(nn.Module):
    def __init__(self, hidden_size, llm_embed_dim):
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear_1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(hidden_size, llm_embed_dim)

    def forward(self, hidden_states):
        return self.linear_2(self.act(self.linear_1(self.pre_norm(hidden_states))))


class MiniCPMV4_6Merger(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.window = c.merge_kernel_size
        d = c.vision_config.hidden_size
        self.mlp = nn.ModuleList(
            MiniCPMV4_6DownsampleMLP(
                prod(self.window) * d, c.text_config.hidden_size if i == c.merger_times - 1 else d
            )
            for i in range(c.merger_times)
        )

    def forward(self, hidden_states, target_sizes):
        groups = hidden_states.squeeze(0).split(target_sizes.prod(-1).tolist())
        outputs = []
        for x, (h, w) in zip(groups, target_sizes.tolist()):
            for mlp in self.mlp:
                x = mlp(_windows(x.reshape(h, w, -1), self.window))
                h, w = h // self.window[0], w // self.window[1]
            outputs.append(x)
        return outputs


class MiniCPMV4_6ModelBase(NativeModelBase):
    config_class = MiniCPMV4_6Config
    base_model_prefix = "model"
    input_modalities = ("image", "text", "video")
    supports_gradient_checkpointing = True
    attn_features = SDPA

    @classmethod
    def _can_set_attn_implementation(cls):
        return True


class MiniCPMV4_6Model(MiniCPMV4_6ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("target_sizes", "downsample_mode"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("target_sizes_videos", "downsample_mode"))

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = MiniCPMV4_6VisionModel(config.vision_config)
        self.language_model = NativeModel.build(config.text_config)
        self.merger = MiniCPMV4_6Merger(config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, target_sizes, downsample_mode=None, **kwargs):
        use = (downsample_mode or self.config.downsample_mode) == "16x"
        out = self.vision_tower(pixel_values, target_sizes, use_vit_merger=use, return_dict=True, **kwargs)
        sizes = (
            target_sizes // target_sizes.new_tensor(self.config.vision_config.window_kernel_size)
            if use
            else target_sizes
        )
        out.pooler_output = self.merger(out.last_hidden_state, sizes)
        return out

    def get_video_features(self, pixel_values_videos, target_sizes_videos, downsample_mode=None, **kwargs):
        return self.get_image_features(pixel_values_videos, target_sizes_videos, downsample_mode, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, features, token_id):
        mask = (
            input_ids == token_id
            if input_ids is not None
            else (inputs_embeds == self.get_input_embeddings().weight[token_id]).all(-1)
        )
        mask = mask.unsqueeze(-1).expand_as(inputs_embeds)
        torch_compilable_check(mask.sum() == features.numel(), "Visual features and placeholder tokens disagree")
        return mask

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        target_sizes=None,
        pixel_values_videos=None,
        target_sizes_videos=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        downsample_mode=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one token representation")
        if inputs_embeds is None:
            inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        outputs = dict(mm_encoder_outputs or {})
        for name, values, sizes, token_id, encode in (
            ("image", pixel_values, target_sizes, self.config.image_token_id, self.get_image_features),
            ("video", pixel_values_videos, target_sizes_videos, self.config.video_token_id, self.get_video_features),
        ):
            if values is not None:
                if name in outputs:
                    raise ValueError(f"Supply one {name} representation")
                outputs[name] = encode(values, sizes, downsample_mode)
            if name in outputs:
                features = torch.cat(outputs[name].pooler_output).to(inputs_embeds)
                mask = self.get_placeholder_mask(input_ids, inputs_embeds, features, token_id)
                inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        text = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(
            **text, image_outputs=outputs.get("image"), video_outputs=outputs.get("video")
        )


class MiniCPMV4_6ForConditionalGeneration(ImageTokenGeneration, MiniCPMV4_6ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("target_sizes", "downsample_mode"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("target_sizes_videos", "downsample_mode"))

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    decoder_type = MiniCPMV4_6Model

    def get_image_features(self, *args, **kwargs):
        return self.model.get_image_features(*args, **kwargs)

    def get_video_features(self, *args, **kwargs):
        return self.model.get_video_features(*args, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        target_sizes=None,
        pixel_values_videos=None,
        target_sizes_videos=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        downsample_mode=None,
        mm_encoder_outputs=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids,
            pixel_values,
            target_sizes,
            pixel_values_videos,
            target_sizes_videos,
            attention_mask,
            position_ids,
            cache,
            inputs_embeds,
            use_cache,
            downsample_mode,
            mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
            if labels is not None
            else None
        )
        return MultimodalCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
        )

    def prepare_inputs_for_generation(self, *args, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and kwargs.get("use_cache", True):
            for name in (
                "pixel_values",
                "target_sizes",
                "pixel_values_videos",
                "target_sizes_videos",
                "mm_encoder_outputs",
            ):
                inputs.pop(name, None)
        return inputs


__all__ = ["MiniCPMV4_6ModelBase", "MiniCPMV4_6Model", "MiniCPMV4_6ForConditionalGeneration"]
