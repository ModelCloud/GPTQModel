# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed visit schedules and FP32 residual routers shared by both SenseNova runtimes."""

import math

import torch
from torch import nn


def awq_embedding_layout(settings, width, vocab):
    if (
        not isinstance(settings, dict)
        or (settings.get("bits"), settings.get("layout"), settings.get("zero_point")) != (4, "row_major", True)
    ):
        raise ValueError("SenseNova AWQ embedding requires row-major INT4 with zero points")
    group = settings.get("group_size")
    if type(group) is not int or group < 1 or width % 8 or width % group:
        raise ValueError("SenseNova AWQ embedding width must divide into INT4 words and scale groups")
    groups = width // group
    return group, {"qweight": (vocab, width // 8), "qzeros": (vocab, (groups + 7) // 8), "scales": (vocab, groups)}


_MHC_FIELDS = frozenset({"start", "end", "streams", "iterations", "fixed_identity", "pre_scale"})


def fixed_visit_plan(loop, mhc, num_layers, layer_types):
    """Physical layer indices in execution order: prefix, `eval_count` loop visits, suffix."""

    if not isinstance(loop, dict):
        raise ValueError("SenseNova-Loop requires explicit loop_settings")
    start, end, count = loop.get("start"), loop.get("end"), loop.get("eval_count")
    if not all(type(value) is int for value in (num_layers, start, end, count)) or not (
        0 <= start < end <= num_layers and count >= 1
    ):
        raise ValueError("Invalid SenseNova-Loop interval or eval_count")
    if loop.get("counts") != [count]:
        raise ValueError("Only fixed-count SenseNova-Loop checkpoints are supported")
    if len(layer_types) != num_layers or set(layer_types) - {"full_attention", "linear_attention"}:
        raise ValueError("Unexpected SenseNova-Loop physical layer types")
    if "full_attention" not in layer_types:
        raise ValueError("SenseNova-Loop requires a full-attention layer for sequence-length tracking")

    if mhc is not None:
        if not isinstance(mhc, dict) or set(mhc) - _MHC_FIELDS:
            raise ValueError("Unknown mHC configuration fields")
        mhc_start, mhc_end, streams, iterations = (mhc.get(key) for key in ("start", "end", "streams", "iterations"))
        if (
            not all(type(value) is int for value in (mhc_start, mhc_end, streams, iterations))
            or not 0 <= mhc_start < mhc_end <= num_layers
            or streams not in (2, 4)
            or iterations < 1
        ):
            raise ValueError("Invalid mHC range, stream count or iterations")
        if type(mhc.get("fixed_identity")) is not bool:
            raise ValueError("mHC fixed_identity must be a boolean")
        scale = mhc.get("pre_scale", 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid mHC pre_scale")
        boundaries = (0, start, end, num_layers)
        if not any(left <= mhc_start < mhc_end <= right for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("mHC cannot cross a SenseNova-Loop phase boundary")

    return tuple(range(start)) + tuple(range(start, end)) * count + tuple(range(end, num_layers))


def sinkhorn(logits, iterations):
    """Normalize routing logits across rows and columns in log space."""

    logits = logits.float()
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


class MHCRouter(nn.Module):
    """FP32 residual-stream router: ``pre`` read weights, ``post`` write weights and a stream mix."""

    _INITIAL_PRE = {2: (0.25, 0.75), 4: (0.0625, 0.1875, 0.25, 0.5)}

    def __init__(self, dim, settings):
        super().__init__()
        self.streams = settings["streams"]
        self.iterations = settings["iterations"]
        self.fixed_identity = settings["fixed_identity"]
        self.pre_scale = settings.get("pre_scale", 1.0)
        output_size = 2 * self.streams + (0 if self.fixed_identity else self.streams**2)
        self.weight = nn.Parameter(torch.empty(output_size, self.streams * dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(output_size, dtype=torch.float32))

    def initial_bias(self):
        """Upstream initialization: logit pre-weights, zero post logits and a dominant mix diagonal."""

        streams = self.streams
        bias = torch.zeros(self.bias.shape, dtype=torch.float32)
        bias[:streams] = torch.logit(torch.tensor(self._INITIAL_PRE[streams], dtype=torch.float32))
        if not self.fixed_identity:
            diagonal = math.log((1 - (streams - 1) / 16) * 16)
            bias[2 * streams:] = (torch.eye(streams) * diagonal).flatten()
        return bias

    def _apply(self, fn, recurse=True):
        # Upstream contract: model-wide dtype casts never demote the routers.
        def keep_fp32(tensor):
            result = fn(tensor)
            if tensor.is_floating_point() and result.dtype != torch.float32:
                if tensor.device.type == "meta" and result.device.type != "meta":
                    return torch.empty_like(result, dtype=torch.float32)
                return tensor.to(device=result.device, dtype=torch.float32)
            return result

        return super()._apply(keep_fp32, recurse=recurse)

    def forward(self, residual):
        if self.weight.dtype != torch.float32 or self.bias.dtype != torch.float32:
            raise RuntimeError("mHC routers require FP32 parameters")
        with torch.autocast(device_type=residual.device.type, enabled=False):
            flat = residual.flatten(-2).float()
            normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
            logits = nn.functional.linear(normalized, self.weight, self.bias)
            streams = self.streams
            pre = logits[..., :streams].sigmoid()
            post = 2 * logits[..., streams:2 * streams].sigmoid()
            if self.fixed_identity:
                mix = torch.eye(streams, device=flat.device, dtype=torch.float32).expand(
                    *flat.shape[:-1], streams, streams
                )
            else:
                mix = sinkhorn(logits[..., 2 * streams:].unflatten(-1, (streams, streams)), self.iterations)
            branch = torch.matmul(pre.to(residual.dtype).unsqueeze(-2), residual).squeeze(-2)
            if self.pre_scale != 1.0:
                branch = branch * self.pre_scale
        return branch, post, mix

    @staticmethod
    def merge(residual, branch, post, mix):
        """Mix residual streams and add the branch output to each stream."""

        with torch.autocast(device_type=residual.device.type, enabled=False):
            mixed_residual = torch.matmul(mix.to(residual.dtype), residual)
            return mixed_residual + post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)


def mhc_residual_layer(hidden, attention_router, mlp_router, attention, mlp, *, open_streams, close_streams):
    streams = attention_router.streams
    if open_streams:
        residual = hidden.unsqueeze(-2).expand(*hidden.shape[:-1], streams, hidden.size(-1)).contiguous()
    else:
        residual = hidden.unflatten(-1, (streams, -1))
    branch, post, mix = attention_router(residual)
    residual = MHCRouter.merge(residual, attention(branch), post, mix)
    branch, post, mix = mlp_router(residual)
    residual = MHCRouter.merge(residual, mlp(branch), post, mix)
    return residual.mean(-2) if close_streams else residual.flatten(-2)
