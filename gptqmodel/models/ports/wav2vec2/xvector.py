# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speaker vectors from time-delay layers and utterance statistics."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, merge_with_config_defaults


@dataclass
class XVectorOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    embeddings: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class TimeDelayLayer(nn.Module):
    def __init__(self, inputs, outputs, kernel, dilation):
        super().__init__()
        self.kernel = nn.Linear(inputs * kernel, outputs)
        self.span = 1 + (kernel - 1) * dilation
        self.dilation = dilation

    def forward(self, frames):
        windows = frames.unfold(1, self.span, 1)[..., ::self.dilation]
        return self.kernel(windows.transpose(-1, -2).flatten(2)).relu()


class SpeakerObjective(nn.Module):
    def __init__(self, width, speakers):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width, speakers))

    def forward(self, logits, labels):
        scores = F.normalize(logits) @ F.normalize(self.weight, dim=0)
        target = labels.reshape(-1)
        margin = F.one_hot(target, scores.size(-1)).to(scores) * 0.4
        return F.cross_entropy((scores - margin) * 30, target)


class XVectorModel(TypedModelBase):
    main_input_name = "input_values"
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        dims, kernels, dilations = config.tdnn_dim, config.tdnn_kernel, config.tdnn_dilation
        if not dims or len(dims) != len(kernels) or len(dims) != len(dilations):
            raise ValueError("Specify one TDNN width, kernel and dilation per time-delay layer")
        width = config.xvector_output_dim
        if min(width, *dims, *kernels, *dilations) < 1:
            raise ValueError("Speaker dimensions and dilations must be positive")
        setattr(self, self.base_model_prefix, self.acoustic_model_class(config))
        self.layer_weights = None
        if config.use_weighted_layer_sum:
            count = config.layers_hidden + 1
            self.layer_weights = nn.Parameter(torch.full((count,), 1 / count))
        self.projector = nn.Linear(config.hidden_size, dims[0])
        self.tdnn = nn.ModuleList(
            TimeDelayLayer(dims[max(0, i - 1)], size, kernels[i], dilations[i]) for i, size in enumerate(dims)
        )
        self.embedding_projection = nn.Linear(2 * dims[-1], width)
        self.classifier = nn.Linear(width, width)
        self.objective = SpeakerObjective(width, config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return None

    def _pool(self, frames, attention_mask):
        if attention_mask is None:
            return torch.cat((frames.mean(1), frames.std(1)), dim=-1)
        # Released XVector pooling counts kernel taps, independent of the dilation
        # used for TDNN sampling. Bound these lengths by the available output.
        counts = self.base_model.feature_lengths(attention_mask.sum(-1))
        counts = (counts - sum(k - 1 for k in self.config.tdnn_kernel)).clamp_max(frames.size(1))
        if (counts < 2).any():
            raise ValueError("Speaker statistics require at least two time-delay frames per utterance")
        valid = (torch.arange(frames.size(1), device=frames.device) < counts[:, None]).unsqueeze(-1)
        n = counts[:, None]
        mean = frames.masked_fill(~valid, 0).sum(1) / n
        residual = (frames - mean[:, None]).masked_fill(~valid, 0)
        std = (residual.square().sum(1) / (n - 1)).sqrt()
        return torch.cat((mean, std), dim=-1)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values, attention_mask=None, labels=None, **kwargs):
        if self.layer_weights is not None:
            kwargs["output_hidden_states"] = True
        output = self.base_model(input_values, attention_mask=attention_mask, **kwargs)
        state = output.last_hidden_state
        if self.layer_weights is not None:
            weights = self.layer_weights.softmax(0)
            state = (torch.stack(output.hidden_states) * weights[:, None, None, None]).sum(0)
        if state.size(1) < 2 + sum(layer.span - 1 for layer in self.tdnn):
            raise ValueError("Speaker statistics require at least two time-delay frames per utterance")
        frames = self.projector(state)
        for layer in self.tdnn:
            frames = layer(frames)
        embeddings = self.embedding_projection(self._pool(frames, attention_mask))
        logits = self.classifier(embeddings)
        return XVectorOutput(
            loss=None if labels is None else self.objective(logits, labels),
            logits=logits, embeddings=embeddings, hidden_states=output.hidden_states, attentions=output.attentions,
        )
