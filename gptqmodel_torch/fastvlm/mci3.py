# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Spatial FastVLM checkpoint layout using the native MobileCLIP blocks."""

from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .vision import MCi


class _Scale(nn.Module):
    def __init__(self, gamma):
        super().__init__()
        self.gamma = gamma

    def forward(self, x):
        return self.gamma * x


class _Attn(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.add_module("qkv", mixer.fused_qkv)
        self.proj = mixer.proj
        self.attn_heads = mixer.attn_heads

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(tokens).reshape(b, h*w, 3, self.attn_heads, c // self.attn_heads)
        y = F.scaled_dot_product_attention(*qkv.permute(2, 0, 3, 1, 4).unbind())
        return self.proj(y.transpose(1, 2).reshape(b, h*w, c)).transpose(1, 2).reshape_as(x)


class _Block(nn.Module):
    def __init__(self, block, attn):
        super().__init__()
        self.attn = attn
        if attn:
            self.norm = block.norm
            self.token_mixer = _Attn(block.token_mixer)
            self.layer_scale_1 = _Scale(block.layer_scale_1)
            self.mlp = block.convffn
            self.layer_scale_2 = _Scale(block.layer_scale_2)
        else:
            self.token_mixer = block.token_mixer
            self.mlp = block.convffn
            self.layer_scale = _Scale(block.layer_scale)

    def forward(self, x):
        if self.attn:
            x = x + self.layer_scale_1(self.token_mixer(self.norm(x)))
            return x + self.layer_scale_2(self.mlp(x))
        x = self.token_mixer(x)
        return x + self.layer_scale(self.mlp(x))


class _Downsample(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.reparam_conv = conv.lkb_reparam
        self.activation = conv.activation

    def forward(self, x):
        return self.activation(self.reparam_conv(x))


class _Excite(nn.Module):
    def __init__(self, se):
        super().__init__()
        self.fc1 = se.reduce
        self.fc2 = se.expand

    def forward(self, x):
        return x * self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True)))).sigmoid()


class _Stage(nn.Module):
    def __init__(self, network, index, attn, downsample):
        super().__init__()
        self.downsample = nn.Identity() if downsample is None else downsample
        if downsample is not None:
            self.downsample.proj[0] = _Downsample(self.downsample.proj[0])
        self.pos_emb = network[index-1] if attn else nn.Identity()
        self.blocks = nn.Sequential(*(_Block(block, attn) for block in network[index]))

    def forward(self, x):
        return self.blocks(self.pos_emb(self.downsample(x)))


class FastVLMEncoder(nn.Module):
    supports_activation_checkpointing = True
    exposes_intermediate_features = True

    def __init__(self, *, inference_mode, layers=(2, 12, 24, 4, 2), embed_dims=(96, 192, 384, 768, 1536),
                 mlp_ratios=(4,)*5):
        super().__init__()
        if not inference_mode:
            raise ValueError("FastVLM requires reparameterized inference weights")
        model = MCi({"layers": layers, "embed_dims": embed_dims, "mlp_ratios": mlp_ratios}).model
        self.stem = model.patch_embed
        self.stages = nn.ModuleList(
            _Stage(model.network, index, i >= 3, model.network[model.out_indices[i-1]+1] if i else None)
            for i, index in enumerate(model.out_indices)
        )
        self.final_conv = model.conv_exp
        self.final_conv.se = _Excite(self.final_conv.se)
        self.grad_checkpointing = False

    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    def forward_intermediates(self, x, indices=None):
        selected = set(range(5)) if indices is None else {range(5)[i] for i in indices}
        x = self.stem(x)
        states = []
        for i, stage in enumerate(self.stages):
            x = checkpoint(stage, x, use_reentrant=False) if self.training and self.grad_checkpointing else stage(x)
            if i in selected:
                states.append(x)
        return self.final_conv(x), states

    def forward_features(self, x):
        return self.forward_intermediates(x, ())[0]

    def forward_head(self, x):
        return x.mean((2, 3))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))
