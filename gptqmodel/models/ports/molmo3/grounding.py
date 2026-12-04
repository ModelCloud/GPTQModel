# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F
from transformers.generation import LogitsProcessor

from ..native.qwen3.modeling_qwen3 import Qwen3RMSNorm, rotate_half


def angular_positions(indices, width, theta):
    inverse_frequency = theta ** (-torch.arange(0, width, 2, device=indices.device).float() / width)
    return indices.float().unsqueeze(-1) * inverse_frequency


def patch_grid(features):
    side = isqrt(features.shape[-2])
    return features.transpose(-1, -2).unflatten(-1, (side, side))


class PatchPositions(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.width, self.theta = config.patch_position_embedding_size, config.patch_rope_theta
        self.proj = nn.Linear(3 * self.width, feature_width)

    def forward(self, indices):
        phase = angular_positions(indices.clamp_min(0), self.width, self.theta)
        features = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-3)
        return self.proj(features.to(self.proj.weight.dtype))


class SubpatchProjector(nn.Module):
    def __init__(self, feature_width, subpatch_width):
        super().__init__()
        self.proj = nn.Linear(feature_width, subpatch_width)

    def forward(self, patches, groups, image_tokens):
        counts = image_tokens.sum(-1)
        batch = len(counts)
        max_groups = int(counts.max())
        live = torch.arange(max_groups, device=counts.device)[None] < counts[:, None]
        group_table = groups.new_full((batch, max_groups, groups.shape[-1]), -1)
        group_table[live] = groups
        patches = patches.flatten(0, 1)[group_table.clamp_min(0)]
        patches = patches.masked_fill(group_table[..., None] < 0, 0)
        return group_table, self.proj(patches), counts.cumsum(0) - counts


class GroundingFeedback(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.text_config.hidden_size
        self.subpatch_embedding = nn.Linear(config.subpatch_hidden_size, hidden)
        self.location_embedding = nn.Embedding(config.subpatch_location_size**2, hidden)

    def forward(self, embeddings, choices, pooled, subpatches, offsets):
        patch, subpatch, location = choices.unbind(-1)
        additions = torch.zeros_like(embeddings)
        batch, step = ((patch >= 0) & (subpatch < 0)).nonzero(as_tuple=True)
        additions[batch, step] = pooled[offsets[batch] + patch[batch, step]].to(additions)
        batch, step = ((subpatch >= 0) & (location < 0) & (patch >= 0)).nonzero(as_tuple=True)
        additions[batch, step] = self.subpatch_embedding(
            subpatches[batch, patch[batch, step], subpatch[batch, step]],
        ).to(additions)
        batch, step = (location >= 0).nonzero(as_tuple=True)
        additions[batch, step] = self.location_embedding(location[batch, step]).to(additions)
        return embeddings + additions


class SubpatchConvolution(nn.Module):
    def __init__(self, input_width, hidden_width, kernel):
        super().__init__()
        self.proj = nn.Conv2d(input_width, hidden_width, 1)
        self.conv = nn.Conv2d(hidden_width, hidden_width, kernel, padding=kernel // 2)

    def forward(self, features):
        return self.conv(F.gelu(self.proj(patch_grid(features)))).flatten(-2).transpose(-1, -2)


class MaskAffinity(nn.Module):
    def __init__(self, input_width, scale):
        super().__init__()
        self.conv = nn.Conv2d(input_width, 8 * scale**2, kernel_size=3, padding=1)
        self.scale = scale

    def forward(self, features):
        return F.pixel_shuffle(self.conv(patch_grid(features)), self.scale)


class SpatialKeys(nn.Module):
    def __init__(self, config):
        super().__init__()
        patch_width = config.subpatch_hidden_size
        output_width = config.point_query_dims[1] + config.point_query_dims[2] * config.subpatch_location_size**2
        self.pooled_patch_gate_up_proj = nn.Linear(config.text_config.hidden_size, 4 * patch_width, bias=False)
        self.subpatch_gate_up_proj = nn.Linear(patch_width, 4 * patch_width, bias=False)
        self.down_proj = nn.Linear(2 * patch_width, output_width)

    def forward(self, pooled, subpatches):
        up, gate = (self.pooled_patch_gate_up_proj(pooled) + self.subpatch_gate_up_proj(subpatches)).chunk(2, -1)
        return self.down_proj(up * F.silu(gate))


@dataclass
class EncodedImage:
    groups: torch.Tensor
    can_point: torch.Tensor
    patch_keys: torch.Tensor
    subpatch_keys: torch.Tensor
    location_keys: torch.Tensor
    phases: torch.Tensor
    affinities: torch.Tensor
    pooled_features: torch.Tensor
    subpatch_features: torch.Tensor
    offsets: torch.Tensor


def rotate(features, phases):
    full_phase = phases.repeat(1, 1, 2) if phases.ndim == 3 else phases.repeat(1, 2)
    return (features * full_phase.cos() + rotate_half(features) * full_phase.sin()).to(features.dtype)


class GroundingImageEncoder(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.config = config
        self.pooled_patch_k_proj = nn.Linear(config.text_config.hidden_size, config.point_query_dims[0])
        self.subpatch_conv = SubpatchConvolution(feature_width, config.subpatch_hidden_size, config.subpatch_conv_kernel)
        self.subpatch_location_k_mlp = SpatialKeys(config)
        self.mask_affinity = MaskAffinity(feature_width, config.subpatch_location_size)

    def forward(self, ids, hidden, pooled, features, groups, subpatches, offsets):
        high = ids == self.config.image_patch_id
        is_image = high | (ids == self.config.image_low_res_id)
        token_indices = torch.argsort(~is_image, dim=-1, stable=True)[:, :groups.shape[1]]
        group_hidden = hidden.gather(1, token_indices.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        valid = groups >= 0
        group_hidden = group_hidden.masked_fill(~valid.any(-1, keepdim=True), 0)
        coords = (high.cumsum(-1) - 1).clamp_min(0).gather(1, token_indices)
        phases = angular_positions(coords, self.config.point_query_dims[0], self.config.pointer_rope_theta)
        patch_keys = rotate(self.pooled_patch_k_proj(group_hidden), phases)
        neighborhood = self.subpatch_conv(features).flatten(0, 1)[groups.clamp_min(0)]
        neighborhood = neighborhood.masked_fill(~valid[..., None], 0)
        local_keys = self.subpatch_location_k_mlp(group_hidden.unsqueeze(-2), subpatches + neighborhood.to(subpatches))
        subpatch_keys, location_keys = local_keys.split(
            (self.config.point_query_dims[1], self.config.point_query_dims[2] * self.config.subpatch_location_size**2), -1,
        )
        return EncodedImage(
            groups, valid & high.gather(1, token_indices).unsqueeze(-1),
            patch_keys, subpatch_keys, location_keys.unflatten(-1, (-1, self.config.point_query_dims[-1])),
            phases, self.mask_affinity(features), pooled, subpatches, offsets,
        )


class GroundingHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.text_config.hidden_size
        patch, subpatch, location = config.point_query_dims
        self.pooled_patch_q_proj = nn.Linear(hidden, patch)
        self.subpatch_q_proj = nn.Linear(hidden, subpatch)
        self.location_classifier = nn.Linear(hidden, config.subpatch_location_size**2)
        self.mask_q_proj = nn.Linear(hidden, patch + subpatch + location)

    def forward(self, hidden):
        return (self.pooled_patch_q_proj(hidden), self.subpatch_q_proj(hidden),
                self.location_classifier(hidden), self.mask_q_proj(hidden))


class MolmoGrounding(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.norm = Qwen3RMSNorm(config.text_config.hidden_size, eps=config.text_config.rms_norm_eps)
        self.image_encoder = GroundingImageEncoder(config, feature_width)
        self.head = GroundingHeads(config)


@dataclass
class GroundingState:
    image: EncodedImage | None = None
    next_feedback: torch.Tensor | None = None
    selected_patch: torch.Tensor | None = None
    selected_subpatch: torch.Tensor | None = None
    point_list_started: torch.Tensor | None = None
    last_ids: torch.Tensor | None = None
    last_patch_ids: torch.Tensor | None = None
    results: list | None = None
    masks: list | None = None
    end_probabilities: list | None = None


@dataclass
class GroundingResult:
    point_indices: list
    mask_indices: list
    mask_scores: list
    point_end_probs: list

    @property
    def grounding_end_prob(self):
        return self.point_end_probs[0] if self.point_end_probs else None


def collect_grounding(state, batch_size):
    records = [GroundingResult([], [], [], []) for _ in range(batch_size)]
    for choices, (anchors, masks), probabilities in zip(state.results, state.masks, state.end_probabilities):
        for row, record in enumerate(records):
            if choices[row, -1] >= 0:
                record.point_indices.append(choices[row].tolist())
            if masks is not None and anchors[row] >= 0:
                record.mask_indices.append(int(anchors[row]))
                record.mask_scores.append(masks[row])
            if probabilities[row] >= 0:
                record.point_end_probs.append(float(probabilities[row]))
    return records


class GroundingTokenProcessor(LogitsProcessor):
    def __init__(self, config, state):
        self.config = config
        self.state = state

    def __call__(self, input_ids, scores):
        state = self.state
        if state.last_ids is None:
            return scores
        config = self.config
        patch_ids = (config.point_patch_id, config.center_patch_id, config.corresponding_patch_id)
        dependent = (config.point_subpatch_id, config.point_loc_id, config.seg_mask_id)
        vocabulary = [index for index in (*patch_ids, *dependent) if index < scores.shape[-1]]
        last = state.last_ids
        patch = torch.isin(last, last.new_tensor(patch_ids))
        resolved = state.selected_patch >= 0
        conditioned = scores.masked_fill((patch & resolved)[:, None], -torch.inf)
        conditioned[:, vocabulary] = scores[:, vocabulary].masked_fill((patch & ~resolved)[:, None], -torch.inf)
        subpatch = last == config.point_subpatch_id
        conditioned = conditioned.masked_fill(subpatch[:, None], -torch.inf)
        conditioned[subpatch, config.point_loc_id] = 0
        location_after_center = (last == config.point_loc_id) & (state.last_patch_ids == config.center_patch_id)
        conditioned[location_after_center, config.center_patch_id] = -torch.inf
        outside_grounding = ~torch.isin(last, last.new_tensor(vocabulary))
        conditioned[:, dependent] = conditioned[:, dependent].masked_fill(outside_grounding[:, None], -torch.inf)
        return conditioned


def decode_point(config, state, ids, queries):
    pooled, subpatch, location, _ = queries
    image = state.image
    batch = torch.arange(ids.shape[0], device=ids.device)
    previous_patch = state.selected_patch.clamp_min(0)
    pooled = rotate(pooled, image.phases[batch, previous_patch])
    patch_score = torch.einsum("bpd,bd->bp", image.patch_keys.float(), pooled.float()) / pooled.shape[-1]**0.5
    patch_score = patch_score.masked_fill(~image.can_point.any(-1), -1e6)
    options = F.pad(patch_score, (0, 1))
    end_prob = options.softmax(-1)[:, -1]
    forced = (ids == config.center_patch_id) | (ids == config.corresponding_patch_id)
    patch_token = (ids == config.point_patch_id) | forced
    is_new_list = ~forced & ~state.point_list_started
    points = (1 - end_prob) > config.presence_threshold
    options[:, :-1] = options[:, :-1].masked_fill((is_new_list & ~points)[:, None], -1e6)
    options[:, -1] = options[:, -1].masked_fill(forced | (is_new_list & points), -torch.inf)
    selected = options.argmax(-1)
    selected = torch.where(selected == patch_score.shape[-1], -1, selected)
    subpatch_token = ids == config.point_subpatch_id
    locate_token = ids == config.point_loc_id
    keys = image.subpatch_keys[batch, previous_patch]
    chosen_subpatch = torch.einsum("bsd,bd->bs", keys.float(), subpatch.float()).argmax(-1)
    missing = torch.full_like(ids, -1)
    result = torch.stack((
        torch.where(patch_token, selected, torch.where(subpatch_token | locate_token, state.selected_patch, missing)),
        torch.where(subpatch_token, chosen_subpatch, torch.where(locate_token, state.selected_subpatch, missing)),
        torch.where(locate_token, location.argmax(-1), missing),
    ), -1)
    state.selected_patch = torch.where(patch_token, selected, state.selected_patch)
    state.selected_subpatch = torch.where(subpatch_token, chosen_subpatch, state.selected_subpatch)
    state.last_patch_ids = torch.where(patch_token, ids, state.last_patch_ids)
    state.point_list_started = torch.where(ids == config.point_patch_id, selected >= 0, state.point_list_started)
    return result, torch.where(patch_token & ~forced, end_prob, -1.0)


def decode_mask(config, state, query):
    image = state.image
    batch = torch.arange(query.shape[0], device=query.device)
    coarse, fine, pixel = query.float().split(config.point_query_dims, -1)
    coarse = rotate(coarse, image.phases[batch, state.selected_patch.clamp_min(0)])
    pooled = torch.einsum("bpd,bd->bp", image.patch_keys.float(), coarse) / coarse.shape[-1]**0.5
    parts = torch.einsum("bpsd,bd->bps", image.subpatch_keys.float(), fine) / fine.shape[-1]**0.5
    locations = torch.einsum("bpsld,bd->bpsl", image.location_keys.float(), pixel) / pixel.shape[-1]**0.5
    logits = pooled[..., None, None] + parts[..., None] + locations
    valid = image.groups >= 0
    grids, _, height, width = image.affinities.shape
    scale = config.subpatch_location_size
    patches = height * width // scale**2
    spatial = logits.new_zeros((grids * patches, scale**2))
    spatial[image.groups[valid]] = logits[valid]
    mask = F.pixel_shuffle(patch_grid(spatial.unflatten(0, (grids, patches))), scale)
    weights = image.affinities.tanh().to(mask) / 8
    neighbors = [0, 1, 2, 3, 5, 6, 7, 8]
    for _ in range(config.mask_diffusion_steps):
        windows = F.unfold(F.pad(mask, (1, 1, 1, 1), mode="replicate"), 3)
        delta = windows[:, neighbors].view(grids, 8, height, width) - mask
        mask = mask + (delta * weights).sum(dim=1, keepdim=True)
    spatial = F.pixel_unshuffle(mask, scale).flatten(-2).transpose(-1, -2).flatten(0, 1)
    blended = spatial[image.groups.clamp_min(0)].sigmoid()
    return blended.masked_fill(~image.can_point[..., None], -1)
