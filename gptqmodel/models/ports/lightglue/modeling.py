# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import eager_gqa_forward

from ..model_entry import TypedModelBase
from ..runtime import ALL_ATTN_FUNCTIONS, can_return_tuple
from ..superglue.modeling import Detector, MatchOutput
from .checkpoint import normalize_checkpoint_state
from .configuration import LightGlueConfig


@dataclass
class LightGlueOutput(MatchOutput):
    prune: torch.Tensor | None = None


def rotate(x, phase):
    dtype = x.dtype
    values = x.float()
    even, odd = values.unflatten(-1, (32, 2)).unbind(-1)
    perpendicular = torch.stack((-odd, even), dim=-1).flatten(-2)
    return (values * phase.cos() + perpendicular * phase.sin()).to(dtype)


class LightGlueAttn(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self.implementation = "eager" if config is None else (config._attn_implementation or "eager")
        self.kv_groups = 1 if config is None else config.num_attention_heads // config.num_key_value_heads
        self.scaling = 64**-0.5
        self.attention_dropout = 0.0 if config is None else config.attention_dropout
        self.is_causal = False
        self.q = nn.Linear(256, 256)
        self.k = nn.Linear(256, 256)
        self.v = nn.Linear(256, 256)
        self.out = nn.Linear(256, 256)

    def forward(self, x, mask, phase=None, **kwargs):
        def split(t):
            return t.unflatten(-1, (4, 64)).transpose(1, 2)

        def source(t):
            return t.unflatten(0, (-1, 2)).flip(1).flatten(0, 1) if phase is None else t

        q, k, v = split(self.q(x)), split(self.k(source(x))), split(self.v(source(x)))
        if phase is not None:
            q, k = rotate(q, phase), rotate(k, phase)
        valid = source(mask)
        additive = torch.zeros((q.size(0), 1, 1, valid.size(-1)), dtype=q.dtype, device=q.device)
        additive = additive.masked_fill(~valid[:, None, None, :], torch.finfo(q.dtype).min)
        attend = ALL_ATTN_FUNCTIONS.get_interface(self.implementation, eager_gqa_forward)
        context, _ = attend(
            self, q, k, v, additive, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.flatten(2))


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(512, 512)
        self.layernorm = nn.LayerNorm(512)
        self.down = nn.Linear(512, 256)

    def forward(self, x, message):
        return x + self.down(F.gelu(self.layernorm(self.up(torch.cat((x, message), -1)))))


class MatchingLayer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.self_attn = LightGlueAttn(config)
        self.mlp = Update()
        self.cross_attn = LightGlueAttn(config)
        self.cross_mlp = Update()

    def forward(self, hidden_states, point_mask, phase, **kwargs):
        x = self.mlp(hidden_states, self.self_attn(hidden_states, point_mask, phase))
        return self.cross_mlp(x, self.cross_attn(x, point_mask))


class Assignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.matchability = nn.Linear(256, 1)
        self.final_projection = nn.Linear(256, 256)

    def forward(self, x, mask, threshold):
        z = self.final_projection(x).float() / 4
        sim = z[0] @ z[1].T
        valid = mask[0, :, None] & mask[1, None, :]
        sim = sim.masked_fill(~valid, -1e9)
        confidence = self.matchability(x).float().sigmoid().squeeze(-1)
        scores = sim.softmax(1) * sim.softmax(0) * confidence[0, :, None] * confidence[1, None, :] * valid
        prob, left = scores.max(1)
        right = scores.argmax(0)
        ids = torch.arange(len(left), device=x.device)
        prob = prob * (right[left] == ids)
        reverse = prob[right] * (left[right] == ids)
        certainty = torch.stack((prob, reverse))
        return torch.stack((left, right)).masked_fill(certainty <= threshold, -1), certainty


class LightGlueForKeypointMatching(TypedModelBase):
    config_class = LightGlueConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.keypoint_detector = Detector()
        self.positional_encoder = nn.Module()
        self.positional_encoder.projector = nn.Linear(2, 32, bias=False)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(MatchingLayer(config) for _ in range(config.layers_hidden))
        self.match_assignment_layers = nn.ModuleList(Assignment() for _ in self.encoder.layers)
        self.token_confidence = nn.ModuleList(
            nn.ModuleDict({"token": nn.Linear(256, 1)}) for _ in range(config.layers_hidden - 1)
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.keypoint_detector.encoder.conv_blocks[0].conv_a

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        if pixel_values.ndim != 5 or pixel_values.size(1) != 2:
            raise ValueError("Expected batch of image pairs")
        x = pixel_values.flatten(0, 1)[:, :1].to(self.get_input_embeddings().weight.dtype)
        h, w = x.shape[-2:]
        xy, _, states, mask = self.keypoint_detector(x)
        size = xy.new_tensor([w, h])
        normalized = (xy - size / 2) / (0.5 * max(w, h))
        phase = self.positional_encoder.projector(normalized.to(x.dtype)).repeat_interleave(2, -1)
        matches = torch.full_like(mask, -1, dtype=torch.long)
        scores = torch.zeros_like(mask, dtype=torch.float32)
        prune = torch.ones_like(matches)
        for start in range(0, len(states), 2):
            pair = slice(start, start + 2)
            self.match(states[pair], mask[pair], phase[pair], matches[pair], scores[pair], prune[pair])

        def batch(t):
            return t.unflatten(0, (pixel_values.size(0), 2))

        return LightGlueOutput(
            matches=batch(matches),
            matching_scores=batch(scores),
            keypoints=batch(xy / size),
            mask=batch(mask.int()),
            prune=batch(prune),
        )

    def match(self, x, mask, phase, matches, scores, prune):
        n = x.size(1)
        if not n:
            return
        # Keep original detector indices through repeated compaction. Each view
        # can retain a different number of points, including none.
        # Preserve the original pair count through pruning, excluding batch padding.
        points = mask.sum().clamp_min(1)
        ids = torch.arange(n, device=x.device).expand(2, -1)
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, point_mask=mask, phase=phase[:, None])
            assignment = self.match_assignment_layers[i]
            if i == len(self.encoder.layers) - 1:
                break
            certainty = self.token_confidence[i].token(x).sigmoid().squeeze(-1)
            cutoff = 0.8 + 0.1 * math.exp(-4 * i / len(self.encoder.layers))
            uncertain = certainty < cutoff
            if self.config.depth_confidence > 0 and 1 - (uncertain & mask).sum() / points > self.config.depth_confidence:
                break
            if self.config.width_confidence > 0:
                keep = mask & (
                    uncertain | (assignment.matchability(x).sigmoid().squeeze(-1) > 1 - self.config.width_confidence)
                )

                def compact(t):
                    return nn.utils.rnn.pad_sequence([v[m] for v, m in zip(t, keep)], batch_first=True)

                x, phase, ids, mask = map(compact, (x, phase, ids, mask))
                if not x.size(1):
                    return
            prune.scatter_add_(1, ids, mask.long())
        indices, prob = assignment(x, mask, self.config.filter_threshold)
        for side in (0, 1):
            valid = mask[side]
            source = ids[side, valid]
            target = indices[side, valid]
            matches[side, source] = torch.where(target >= 0, ids[1 - side, target], -1)
            scores[side, source] = prob[side, valid]
