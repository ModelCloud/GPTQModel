"""ERNIE 4.5 multimodal decoder with modality-specific routed experts."""

import copy

import torch
from torch import nn
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from .. import _qwen2_vision as vision
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from ..configuration_vision_geometry import normalize_video_timing
from ..ernie4_5_moe import modeling_ernie4_5_moe as core
from .configuration_ernie4_5_vl_moe import Ernie4_5_VLMoeConfig, Ernie4_5_VLMoeTextConfig, Ernie4_5_VLMoeVisionConfig


class Ernie4_5_VLMoeRMSNorm(core.Ernie4_5_MoeRMSNorm):
    pass


class Ernie4_5_VLMoeTextAttention(core.Ernie4_5_MoeAttention):
    pass


class Ernie4_5_VLMoeMLP(core.Ernie4_5_MoeMLP):
    pass


class Ernie4_5_VLMoeMoeStatics(core.Ernie4_5_MoeStatics):
    pass


class Ernie4_5_VLMoeMoeTopKRouter(core.Ernie4_5_MoeTopKRouter):
    def __init__(self, config):
        super().__init__(config)
        self.moe_statics = Ernie4_5_VLMoeMoeStatics(config)


class Ernie4_5_VLMoeMoeExperts(core.Ernie4_5_MoeExperts):
    pass


class Ernie4_5_VLMoePreTrainedModel(core.Ernie4_5_MoePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Ernie4_5_VLMoeConfig

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        from .checkpoint import scope_text_router_conversion

        load_config = scope_text_router_conversion(model, load_config)
        return core.Ernie4_5_MoePreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, load_config, expected_keys,
        )


class Ernie4_5_VLMoePatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(config.in_channels * config.patch_size**2, config.hidden_size, bias=False)

    def forward(self, pixels):
        return self.proj(pixels.to(self.proj.weight.dtype))


class Ernie4_5_VLMoeVisionBlock(vision.VisionBlock):
    def __init__(self, config):
        settings = copy.copy(config)
        settings.mlp_ratio = config.intermediate_size / config.hidden_size
        super().__init__(settings, config.hidden_size, False)
        self.self_attn.config = config


class Ernie4_5_VLMoeVisionTransformerPretrainedModel(Ernie4_5_VLMoePreTrainedModel):
    config_class = Ernie4_5_VLMoeVisionConfig
    _can_record_outputs = {"hidden_states": Ernie4_5_VLMoeVisionBlock, "attentions": vision.VisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.patch_embed = Ernie4_5_VLMoePatchEmbed(config)
        self.rotary_emb = vision.AxialRotaryEmbedding(config)
        self.blocks = nn.ModuleList(Ernie4_5_VLMoeVisionBlock(config) for _ in range(config.layers_hidden))
        self.ln = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.spatial_merge_size = config.spatial_merge_size
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embed(hidden_states)
        pos = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rope = self.rotary_emb(x, pos)
        cu, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        for block in self.blocks:
            x = block(x, cu_seqlens=cu, position_embeddings=rope, max_seqlen=maximum)
        return BaseModelOutput(last_hidden_state=self.ln(x))


class Ernie4_5_VLMoeVisionMLP(nn.Module):
    def __init__(self, input_width, width, eps):
        super().__init__()
        self.up = nn.Linear(input_width, width)
        self.act_fn = nn.GELU()
        self.down = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width, eps=eps)

    def forward(self, x):
        return self.ln(self.down(self.act_fn(self.up(x))))


class Ernie4_5_VLMoeVariableResolutionResamplerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        v, t = config.vision_config, config.text_config
        self.spatial_merge_size, self.temporal_merge_size = v.spatial_merge_size, v.temporal_merge_size
        width = v.hidden_size * v.spatial_merge_size**2
        self.spatial_linear = Ernie4_5_VLMoeVisionMLP(width, width, v.rms_norm_eps)
        self.temporal_linear = Ernie4_5_VLMoeVisionMLP(width * v.temporal_merge_size, width, v.rms_norm_eps)
        self.mlp = nn.Linear(width, t.hidden_size)
        self.after_norm = Ernie4_5_VLMoeRMSNorm(t.hidden_size, t.rms_norm_eps)

    def forward(self, x, grid_thw):
        merged = self.spatial_linear(x.reshape(-1, self.spatial_linear.up.in_features))
        chunks = []
        sizes = grid_thw.prod(-1) // self.spatial_merge_size**2
        for (frames, h, w), part in zip(grid_thw.tolist(), merged.split(sizes.tolist())):
            seq = part.reshape(frames, -1, part.size(-1))
            padding = -frames % self.temporal_merge_size
            if padding:
                seq = torch.cat((seq, seq[-1:].expand(padding, -1, -1)))
            chunks.append(seq.unflatten(0, (-1, self.temporal_merge_size)).transpose(1, 2).flatten(2).flatten(0, 1))
        return self.after_norm(self.mlp(self.temporal_linear(torch.cat(chunks))))


class Ernie4_5_VLMoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.moe_num_experts
        self.router = Ernie4_5_VLMoeMoeTopKRouter(config)
        self.experts = Ernie4_5_VLMoeMoeExperts(config)

    def forward(self, x):
        logits, weights, indices = self.router(x)
        return self.experts(x, indices, weights), logits


class Ernie4_5_VLMoeMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        for i, name in enumerate(("text_moe", "vision_moe")):
            settings = core.Ernie4_5_MoeConfig.from_dict(
                {
                    **config.to_dict(),
                    "moe_intermediate_size": config.moe_intermediate_size[i],
                    "moe_num_shared_experts": 0,
                }
            )
            settings._experts_implementation = config._experts_implementation
            branch = Ernie4_5_VLMoeSparseMoeBlock(settings)
            branch.experts.config = config
            setattr(self, name, branch)
        self.shared_experts = Ernie4_5_VLMoeMLP(
            config, config.moe_intermediate_size[0] * config.moe_num_shared_experts
        )

    def forward(self, x, modality=None):
        flat = x.flatten(0, 1)
        if modality is None:
            routed, logits = self.text_moe(flat)
        else:
            visual = modality.flatten().bool()
            routed = torch.empty_like(flat)
            logits = flat.new_empty((flat.size(0), self.text_moe.num_experts), dtype=torch.float32)
            for mask, experts in ((~visual, self.text_moe), (visual, self.vision_moe)):
                if mask.any():
                    updates, scores = experts(flat[mask])
                    routed[mask] = updates
                    logits[mask] = scores
        return routed.reshape_as(x) + self.shared_experts(x), logits


class Ernie4_5_VLMoeDecoderLayer(core.Ernie4_5_MoeDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.self_attn = Ernie4_5_VLMoeTextAttention(config, layer_idx)
        self.self_attn.layer_type = "full_attention"
        self.mlp = (
            Ernie4_5_VLMoeMoeBlock(config)
            if config.mlp_layer_types[layer_idx] == "sparse"
            else Ernie4_5_VLMoeMLP(config)
        )
        self.input_layernorm = Ernie4_5_VLMoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Ernie4_5_VLMoeRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        moe_mm_token_type_ids=None,
        **kwargs,
    ):
        attn, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            cache=cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        x = hidden_states + attn
        z = self.post_attention_layernorm(x)
        return x + (
            self.mlp(z, moe_mm_token_type_ids)[0] if isinstance(self.mlp, Ernie4_5_VLMoeMoeBlock) else self.mlp(z)
        )


class Ernie4_5_VLMoeTextRotaryEmbedding(core.Ernie4_5_MoeRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        freq, scale = core.Ernie4_5_MoeRotaryEmbedding.compute_default_rope_parameters(config, **kwargs)
        row, col, _ = config.rope_parameters.get("mrope_section", (22, 22, 20))
        spatial = freq[: row + col]
        return torch.cat((spatial[::2], spatial[1::2], freq[row + col :])), scale

    def forward(self, x, position_ids):
        # Replay callers such as the AWQ scale search pass the decoder's
        # (batch, sequence) positions. The mrope layout needs one row per axis,
        # matching the text model's own expansion before it calls this module.
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        cos, sin = super().forward(x, position_ids)
        row, col, time = self.config.rope_parameters.get("mrope_section", (22, 22, 20))

        def select(value):
            rows = value[1, ..., :row]
            cols = value[2, ..., row : row + col]
            interleaved = torch.stack((rows, cols), dim=-1).flatten(-2)
            half = torch.cat((interleaved, value[0, ..., row + col : row + col + time]), dim=-1)
            return torch.cat((half, half), -1)

        return select(cos), select(sin)


class Ernie4_5_VLMoeTextModel(MultimodalTextModel, Ernie4_5_VLMoePreTrainedModel):
    config_class = Ernie4_5_VLMoeTextConfig
    norm_class = Ernie4_5_VLMoeRMSNorm
    layer_class = Ernie4_5_VLMoeDecoderLayer
    rotary_class = Ernie4_5_VLMoeTextRotaryEmbedding
    output_class = MoeModelOutputWithPast
    _can_record_outputs = {
        "hidden_states": Ernie4_5_VLMoeDecoderLayer,
        "attentions": core.Ernie4_5_MoeAttention,
        "router_logits": OutputRecorder(Ernie4_5_VLMoeMoeBlock, index=1),
    }


class Ernie4_5_VLMoeModel(CompositeModel, Ernie4_5_VLMoePreTrainedModel):
    config_class = Ernie4_5_VLMoeConfig
    output_class = MultimodalMoeBaseModelOutputWithPast

    def __init__(self, config):
        normalize_video_timing(config.vision_config)
        Ernie4_5_VLMoePreTrainedModel.__init__(self, config)
        self.language_model = Ernie4_5_VLMoeTextModel._from_config(config.text_config)
        self.vision_tower = Ernie4_5_VLMoeVisionTransformerPretrainedModel._from_config(config.vision_config)
        self.resampler_model = Ernie4_5_VLMoeVariableResolutionResamplerModel(config)
        self.rope_deltas = None
        self.post_init()

    @property
    def visual(self):
        return self.vision_tower

    def get_rope_index(
        self,
        input_ids,
        mm_token_type_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        if video_grid_thw is not None:
            video_grid_thw = video_grid_thw.clone()
            merge = self.config.vision_config.temporal_merge_size
            video_grid_thw[:, 0] = (video_grid_thw[:, 0] + merge - 1) // merge
        return super().get_rope_index(
            input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask, second_per_grid_ts
        )

    def _features(self, pixels, grid, **kwargs):
        result = self.vision_tower(pixels, grid, return_dict=True, **kwargs)
        pooled = self.resampler_model(result.last_hidden_state, grid)
        frames, h, w = grid.unbind(-1)
        temporal = self.config.vision_config.temporal_merge_size
        sizes = ((frames + temporal - 1) // temporal) * h * w // self.visual.spatial_merge_size**2
        output = BaseModelOutputWithPooling(**result)
        output["pooler_output"] = pooled.split(sizes.tolist())
        return output


class Ernie4_5_VLMoeForConditionalGeneration(ConditionalGeneration, Ernie4_5_VLMoePreTrainedModel):
    config_class = Ernie4_5_VLMoeConfig
    composite_class = Ernie4_5_VLMoeModel
    output_class = MultimodalMoeCausalLMOutputWithPast

    @staticmethod
    def router_auxiliary_loss(router_logits, expert_count, top_k, attention_mask):
        scores = torch.cat(router_logits).softmax(-1)
        assignments = nn.functional.one_hot(scores.topk(top_k, dim=-1).indices, expert_count).sum(1).float()
        if attention_mask is None:
            frequency, importance = assignments.mean(0), scores.mean(0)
        else:
            mask = attention_mask.flatten().repeat(scores.size(0) // attention_mask.numel()).unsqueeze(-1)
            frequency = (assignments * mask).sum(0) / mask.sum()
            importance = (scores * mask).sum(0) / mask.sum()
        return (frequency * importance).sum() * expert_count


Ernie4_5_VL_MoeModel = Ernie4_5_VLMoeModel
Ernie4_5_VL_MoePreTrainedModel = Ernie4_5_VLMoePreTrainedModel
Ernie4_5_VL_MoeTextModel = Ernie4_5_VLMoeTextModel
Ernie4_5_VL_MoeForConditionalGeneration = Ernie4_5_VLMoeForConditionalGeneration
Ernie4_5_VL_MoeVisionTransformerPretrainedModel = Ernie4_5_VLMoeVisionTransformerPretrainedModel
Ernie4_5_VL_MoeVariableResolutionResamplerModel = Ernie4_5_VLMoeVariableResolutionResamplerModel
__all__ = [
    name
    for name in globals()
    if name.startswith(("Ernie4_5_VLMoe", "Ernie4_5_VL_Moe")) and name.endswith(("Model", "Generation"))
]
