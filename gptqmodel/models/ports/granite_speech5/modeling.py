# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-local acoustic attention with temporal subsampling and CTC feedback."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_grouped_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective

from ..ctc import greedy_ctc_output
from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutput,
    CausalLMOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import ForCTCLoss
from ..speech_to_text.modeling import Speech2TextMLP
from .checkpoint import conditioning_owner, normalize_checkpoint
from .configuration import GraniteSpeech5CTCConfig, GraniteSpeech5EncoderConfig


def subsample_mask(keep, factor):
    if keep is None or factor == 1:
        return keep
    full = keep.shape[1] // factor
    return keep[:, :full * factor].unflatten(1, (full, factor)).all(-1)


class GraniteSpeech5Attn(nn.Module):
    is_causal = False
    kv_groups = 1

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.scaling = config.head_dim ** -0.5
        self.projected_width = config.head_dim * config.attn_heads
        self.q = nn.Linear(config.hidden_size, self.projected_width, bias=False)
        self.k = nn.Linear(config.hidden_size, self.projected_width, bias=False)
        self.v = nn.Linear(config.hidden_size, self.projected_width, bias=False)
        self.out = nn.Linear(self.projected_width, config.hidden_size)
        self.relative_key_embedding = nn.Embedding(2 * config.relative_position_limit + 1, config.head_dim)

    def forward(self, hidden, keep):
        batch, frames, _ = hidden.shape
        window = self.config.attention_window
        pad = (-frames) % window

        # Keep the projection inputs at the true sequence length for activation capture.
        def blocks(projection):
            projected = projection(hidden)
            return F.pad(projected, (0, 0, 0, pad)).reshape(
                -1, window, self.config.attn_heads, self.config.head_dim,
            ).transpose(1, 2)

        q, k, v = (blocks(projection) for projection in (self.q, self.k, self.v))
        positions = torch.arange(window, device=q.device)
        offsets = torch.arange(1 - window, window, device=q.device)
        relative_keys = self.relative_key_embedding(offsets + self.config.relative_position_limit) * self.scaling
        # Each query needs a shifted view of the same distance table. Reverse
        # the resulting key axis to index query position minus key position.
        relative_windows = relative_keys.unfold(0, window, 1)
        positions_first = q.permute(2, 0, 1, 3).flatten(1, 2)
        bias = (positions_first @ relative_windows).reshape(
            window, q.shape[0], self.config.attn_heads, window,
        ).permute(1, 2, 0, 3).index_select(-1, positions.flip(0))
        if keep is not None or pad:
            if keep is None:
                keep = torch.ones((batch, frames), dtype=torch.bool, device=q.device)
            keys = F.pad(keep, (0, pad), value=False).reshape(-1, 1, 1, window)
            bias.masked_fill_(~keys, torch.finfo(bias.dtype).min)

        attend = self.config.attention_plan.kernel or eager_grouped_attn
        context, _ = attend(
            self, q, k, v, attention_mask=bias, scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
        )
        return self.out(context.reshape(batch, -1, self.projected_width)[:, :frames])


class GraniteSpeech5Convolution(nn.Module):
    def __init__(self, config, stride):
        super().__init__()
        channels = config.hidden_size * config.conv_expansion_factor
        self.up = nn.Linear(config.hidden_size, 2 * channels)
        self.depth_conv = nn.Conv1d(
            channels, channels, config.conv_kernel_size, stride=stride, padding=config.conv_kernel_size // 2,
            groups=channels, bias=False,
        )
        self.batchnorm = nn.BatchNorm1d(channels, dtype=torch.float32)
        self.down = nn.Linear(channels, config.hidden_size)

    def forward(self, hidden, keep):
        gated = F.glu(self.up(hidden), dim=-1)
        if keep is not None:
            gated = gated.masked_fill(~keep[..., None], 0)
        activated = F.silu(self.batchnorm(self.depth_conv(gated.transpose(1, 2))))
        return self.down(activated.transpose(1, 2))


class GraniteSpeech5Conditioning(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ctc_head = nn.Linear(config.hidden_size, config.vocab)
        self.feedback = nn.Linear(config.vocab, config.hidden_size)

    def forward(self, hidden):
        return hidden + self.feedback(self.ctc_head(hidden).softmax(dim=-1))


class GraniteSpeech5Layer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.layer_idx = index
        self.prior_subsampling = 2 ** sum(previous < index for previous in config.subsampling_layers)
        self.stride = 2 if index in config.subsampling_layers else 1
        self.self_conditioning = GraniteSpeech5Conditioning(config) if index == config.conditioning_layer else None
        self.mlp_before_layernorm = nn.LayerNorm(config.hidden_size)
        self.mlp_before = Speech2TextMLP(config, bias=config.attention_bias)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        self.self_attn = GraniteSpeech5Attn(config)
        self.conv_layernorm = nn.LayerNorm(config.hidden_size)
        self.conv = GraniteSpeech5Convolution(config, self.stride)
        self.mlp_layernorm = nn.LayerNorm(config.hidden_size)
        self.mlp = Speech2TextMLP(config, bias=config.attention_bias)
        self.final_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        if self.self_conditioning is not None:
            hidden_states = self.self_conditioning(hidden_states)
        hidden = hidden_states + 0.5 * self.mlp_before(self.mlp_before_layernorm(hidden_states))
        hidden = hidden + self.self_attn(self.self_attn_layer_norm(hidden), attention_mask)
        convolution = self.conv(self.conv_layernorm(hidden), attention_mask)
        if self.stride == 2:
            hidden = hidden.unfold(1, 2, 2).mean(dim=-1)
        hidden = hidden + convolution[:, :hidden.shape[1]]
        return self.final_layernorm(hidden + 0.5 * self.mlp(self.mlp_layernorm(hidden)))


@dataclass
class GraniteSpeech5EncoderOutput(BaseModelOutput):
    attention_mask: torch.Tensor | None = None


class GraniteSpeech5Encoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask", "output_attention_mask"))

    config_class = GraniteSpeech5EncoderConfig
    main_input_name = "input_features"
    base_model_prefix = "encoder"
    input_modalities = ("audio",)
    supports_gradient_checkpointing = True
    attn_features = SDPA
    strict_fp32_patterns = ["conv.batchnorm"]
    no_split_modules = ["GraniteSpeech5Layer"]
    _can_record_outputs = {"hidden_states": GraniteSpeech5Layer}

    def __init__(self, config):
        super().__init__(config)
        self.input_projection = nn.Linear(4 * config.mel_bins, config.hidden_size)
        self.layers = nn.ModuleList(GraniteSpeech5Layer(config, index) for index in range(config.layers_hidden))
        self.post_init()

    def _normalize_checkpoint_state_dict(self, state_dict):
        return normalize_checkpoint(state_dict, self.config)

    def feature_lengths(self, lengths):
        return lengths // self.config.subsampling_factor

    def feature_mask(self, attention_mask, frames):
        return torch.arange(frames, device=attention_mask.device) < self.feature_lengths(attention_mask.sum(-1))[:, None]

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, attention_mask=None, output_attention_mask=True, **kwargs):
        if (
            input_features.ndim != 3
            or input_features.shape[0] == 0
            or input_features.shape[1] < self.config.subsampling_factor
            or input_features.shape[2] != self.input_projection.in_features
        ):
            raise ValueError("Granite Speech 5 requires nonempty stacked log-mel features with enough frames to subsample")
        hidden = self.input_projection(input_features.to(dtype=self.input_projection.weight.dtype))
        keep = None
        if attention_mask is not None:
            if attention_mask.shape != input_features.shape[:2]:
                raise ValueError("Granite Speech 5 attention_mask must match the acoustic batch and frames")
            keep = attention_mask.to(device=hidden.device, dtype=torch.bool)
            hidden = hidden.masked_fill(~keep[..., None], 0)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=keep, **kwargs)
            keep = subsample_mask(keep, layer.stride)
        return GraniteSpeech5EncoderOutput(
            last_hidden_state=hidden, attention_mask=keep.int() if output_attention_mask and keep is not None else None,
        )


class GraniteSpeech5ForCTC(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    objective = Objective.CTC
    config_class = GraniteSpeech5CTCConfig
    main_input_name = "input_features"
    base_model_prefix = "encoder"
    input_modalities = ("audio",)
    supports_gradient_checkpointing = True
    attn_features = SDPA
    strict_fp32_patterns = ["conv.batchnorm"]
    no_split_modules = ["GraniteSpeech5Layer"]

    def __init__(self, config):
        super().__init__(config)
        self.encoder = GraniteSpeech5Encoder(config.encoder_config)
        self.lm_head = nn.Linear(config.encoder_config.hidden_size, config.vocab)
        owner = conditioning_owner(config.encoder_config)
        self._tied_weights_keys = {
            f"lm_head.{slot}": f"encoder.{owner}.ctc_head.{slot}" for slot in ("weight", "bias")
        }
        self.post_init()

    def _normalize_checkpoint_state_dict(self, state_dict):
        return normalize_checkpoint(state_dict, self.config.encoder_config)

    def get_input_embeddings(self):
        return None

    def get_output_embeddings(self):
        return self.lm_head

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_features, attention_mask=None, labels=None, **kwargs):
        if labels is not None:
            kwargs["output_attention_mask"] = True
        output = self.encoder(input_features, attention_mask=attention_mask, **kwargs)
        logits = self.lm_head(output.last_hidden_state)
        loss = None
        if labels is not None:
            lengths = (
                output.attention_mask.sum(-1) if output.attention_mask is not None
                else logits.new_full((logits.size(0),), logits.size(1), dtype=torch.long)
            )
            loss = ForCTCLoss(
                logits, labels, lengths, self.config.pad_token_id,
                reduction=self.config.ctc_loss_reduction, zero_infinity=self.config.ctc_zero_infinity,
            )
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=output.hidden_states)

    @torch.no_grad()
    def generate(self, input_features=None, attention_mask=None, return_dict_in_generate=False,
                 compile_config=None, *, inputs=None, **kwargs):
        if (input_features is None) == (inputs is None):
            raise ValueError("Supply acoustic features exactly once using inputs or input_features")
        call = self if compile_config is None else self.get_compiled_call(compile_config)
        output = call(input_features if inputs is None else inputs, attention_mask=attention_mask, return_dict=True,
                      **kwargs)
        return greedy_ctc_output(
            output, attention_mask, self.encoder.feature_mask, self.config.pad_token_id,
            return_dict_in_generate=return_dict_in_generate,
        )
