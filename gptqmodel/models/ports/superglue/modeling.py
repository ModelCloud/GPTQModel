# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import SuperGlueConfig


@dataclass
class MatchOutput(ModelOutput):
    matches: torch.Tensor | None = None
    matching_scores: torch.Tensor | None = None
    keypoints: torch.Tensor | None = None
    mask: torch.Tensor | None = None


class StemBlock(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.conv_a = nn.Conv2d(channels, width, 3, padding=1)
        self.conv_b = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return self.conv_b(self.conv_a(x).relu()).relu()


def maxima(scores):
    def pool(x):
        return F.max_pool2d(x, 9, 1, 4)

    keep = scores == pool(scores)
    for _ in range(2):
        near = pool(keep.float()) > 0
        candidates = scores.masked_fill(near, 0)
        keep = keep | (~near & (candidates == pool(candidates)))
    return scores * keep


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.conv_blocks = nn.ModuleList(
            StemBlock(a, b) for a, b in [(1, 64), (64, 64), (64, 128), (128, 128)]
        )
        self.keypoint_decoder = nn.Module()
        self.keypoint_decoder.conv_score_a = nn.Conv2d(128, 256, 3, padding=1)
        self.keypoint_decoder.conv_score_b = nn.Conv2d(256, 65, 1)
        self.descriptor_decoder = nn.Module()
        self.descriptor_decoder.conv_descriptor_a = nn.Conv2d(128, 256, 3, padding=1)
        self.descriptor_decoder.conv_descriptor_b = nn.Conv2d(256, 256, 1)

    def forward(self, x):
        for index, block in enumerate(self.encoder.conv_blocks):
            x = block(F.max_pool2d(x, 2) if index else x)
        head = self.keypoint_decoder
        logits = head.conv_score_b(head.conv_score_a(x).relu())
        scores = maxima(F.pixel_shuffle(logits.softmax(1)[:, :64], 8)).squeeze(1)
        head = self.descriptor_decoder
        desc = F.normalize(head.conv_descriptor_b(head.conv_descriptor_a(x).relu()))
        h, w = scores.shape[-2:]
        points = [(s[4:-4, 4:-4] > 0.005).nonzero().flip(1) + 4 for s in scores]
        xy = nn.utils.rnn.pad_sequence(points, batch_first=True)
        mask = xy[..., 0] > 0
        strength = scores.flatten(1).gather(1, xy[..., 1] * w + xy[..., 0]) * mask
        grid = (xy.float() - 3.5) / x.new_tensor([w - 4.5, h - 4.5], dtype=torch.float32) * 2 - 1
        features = F.grid_sample(desc.float(), grid[:, None], align_corners=True).squeeze(2)
        return (
            xy.float(),
            strength,
            F.normalize(features, dim=1).transpose(1, 2).to(x.dtype) * mask[..., None],
            mask,
        )


class PointLayer(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.linear = nn.Linear(a, b)
        self.batch_norm = nn.BatchNorm1d(b)

    def forward(self, x):
        return self.batch_norm(self.linear(x).transpose(1, 2)).transpose(1, 2).relu()


class GraphBlock(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        self.self_attn = nn.ModuleDict({k: nn.Linear(256, 256) for k in ("q", "k", "v", "out")})
        self.mlp = nn.ModuleDict(
            {"up": nn.Linear(512, 512), "batch_norm": nn.BatchNorm1d(512), "down": nn.Linear(512, 256)}
        )

    def forward(self, hidden_states, point_mask=None, **kwargs):
        def source(t):
            return t.unflatten(0, (-1, 2)).flip(1).flatten(0, 1) if self.cross else t

        def heads(t):
            return t.unflatten(-1, (4, 64)).transpose(1, 2)

        a = self.self_attn
        y = source(hidden_states)
        weights = heads(a.q(hidden_states)) @ heads(a.k(y)).transpose(-1, -2) / 8
        if point_mask is not None:
            weights = weights.masked_fill(~source(point_mask)[:, None, None, :], torch.finfo(weights.dtype).min)
        message = weights.softmax(-1) @ heads(a.v(y))
        joined = torch.cat((hidden_states, a.out(message.transpose(1, 2).flatten(2))), -1)
        z = self.mlp.batch_norm(self.mlp.up(joined).transpose(1, 2)).transpose(1, 2)
        return hidden_states + self.mlp.down(z.relu())


class SuperGlueForKeypointMatching(TypedModelBase):
    config_class = SuperGlueConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.keypoint_detector = Detector()
        self.keypoint_encoder = nn.Module()
        widths = [3, *config.keypoint_encoder_sizes]
        self.keypoint_encoder.encoder = nn.Sequential(
            *(PointLayer(a, b) for a, b in zip(widths, widths[1:])), nn.Linear(widths[-1], 256)
        )
        self.gnn = nn.Module()
        self.gnn.layers = nn.ModuleList(GraphBlock(kind == "cross") for kind in config.gnn_layers_types)
        self.final_projection = nn.Module()
        self.final_projection.final_proj = nn.Linear(256, 256)
        self.bin_score = nn.Parameter(torch.ones(()))
        self.post_init()

    def get_input_embeddings(self):
        return self.keypoint_detector.encoder.conv_blocks[0].conv_a

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        if pixel_values.ndim != 5 or pixel_values.size(1) != 2:
            raise ValueError("Expected batch of image pairs")
        x = pixel_values.flatten(0, 1)[:, :1].to(self.get_input_embeddings().weight.dtype)
        h, w = x.shape[-2:]
        xy, scores, features, mask = self.keypoint_detector(x)
        size = xy.new_tensor([w, h])
        points = (xy - size / 2) / (0.7 * max(w, h))
        if xy.size(1):
            states = features + self.keypoint_encoder.encoder(
                torch.cat((points, scores[..., None]), -1).to(features.dtype)
            )
            for layer in self.gnn.layers:
                states = layer(states, point_mask=mask)
            z = self.final_projection.final_proj(states).float()
            matches, confidence = self.assign(z, mask)
        else:
            matches = mask.long()
            confidence = scores

        def pair(t):
            return t.unflatten(0, (pixel_values.size(0), 2))

        return MatchOutput(
            matches=pair(matches), matching_scores=pair(confidence), keypoints=pair(xy / size), mask=pair(mask.int())
        )

    def assign(self, z, mask):
        # The dustbin absorbs a complete view. Working in log space avoids
        # exponentiating high-similarity pairs during Sinkhorn normalization.
        n = z.size(1)
        similarity = z[::2] @ z[1::2].transpose(1, 2) / 16
        valid = mask[::2, :, None] & mask[1::2, None, :]
        transport = self.bin_score.float().expand(len(similarity), n + 1, n + 1).clone()
        transport[:, :n, :n] = similarity.masked_fill(~valid, -1e9)
        marginal = z.new_ones(n + 1)
        marginal[-1] = n
        target = marginal.log()
        v = 0
        for _ in range(self.config.sinkhorn_iterations):
            u = target - torch.logsumexp(transport + v, dim=2, keepdim=True).squeeze(2)
            v = (target - torch.logsumexp(transport + u[:, :, None], dim=1))[:, None, :]
        plan = (transport + u[:, :, None] + v)[:, :n, :n]
        score, left = plan.max(2)
        right = plan.argmax(1)
        ids = torch.arange(n, device=z.device)
        both = right.gather(1, left) == ids
        prob = score.exp() * both
        reverse = prob.gather(1, right) * (left.gather(1, right) == ids)
        confidence = torch.stack((prob, reverse), 1).flatten(0, 1)
        indices = torch.stack((left, right), 1).flatten(0, 1)
        return indices.masked_fill(confidence <= self.config.matching_threshold, -1), confidence
