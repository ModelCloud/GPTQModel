# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GOT-OCR2 patch encoding with a packed Qwen2 language model."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import _ATTENTION_SCORE_ELEMENTS
from .llama import StandaloneQwen2, _positive_float, _positive_int, _UnpaddedCausalMask
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_index


class _GridAttention(nn.Module):
    def __init__(self, config, side):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.head_dim = width // self.heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(width, 3 * width, bias=config["qkv_bias"])
        self.proj = nn.Linear(width, width)
        shape = (2 * side - 1, self.head_dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(shape)) if config["use_rel_pos"] else None
        self.rel_pos_w = nn.Parameter(torch.zeros(shape)) if config["use_rel_pos"] else None

    @staticmethod
    def relative_positions(table, size):
        length = 2 * size - 1
        if table.size(0) != length:
            table = F.interpolate(table.T[None], size=length, mode="linear", align_corners=False)[0].T
        index = torch.arange(size, device=table.device)
        return table[index[:, None] - index + size - 1]

    def forward(self, grid):
        batch, height, width, channels = grid.shape
        count = height * width
        projections = self.qkv(grid).reshape(batch, count, 3, self.heads, self.head_dim)
        query, key, value = projections.permute(2, 0, 3, 1, 4).unbind()
        keys = key.transpose(-1, -2)
        rows = max(1, _ATTENTION_SCORE_ELEMENTS // (batch * self.heads * count))
        result = torch.empty_like(query)
        if self.rel_pos_h is not None:
            vertical = self.relative_positions(self.rel_pos_h, height)
            horizontal = self.relative_positions(self.rel_pos_w, width)
        for start in range(0, count, rows):
            stop = min(count, start + rows)
            tile = query[:, :, start:stop]
            scores = (tile * self.scale) @ keys
            if self.rel_pos_h is not None:
                indices = torch.arange(start, stop, device=grid.device)
                offset_y = torch.einsum("bhtd,tyd->bhty", tile, vertical[indices // width])
                offset_x = torch.einsum("bhtd,txd->bhtx", tile, horizontal[indices % width])
                scores.add_((offset_y.unsqueeze(-1) + offset_x.unsqueeze(-2)).flatten(-2))
            result[:, :, start:stop] = scores.softmax(-1) @ value
        return self.proj(result.transpose(1, 2).reshape(batch, height, width, channels))


class _GridBlock(nn.Module):
    def __init__(self, config, side, local_window):
        super().__init__()
        width = config["hidden_size"]
        self.local_window = local_window
        self.layer_norm1 = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.attn = _GridAttention(config, local_window or side)
        self.layer_norm2 = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.mlp = nn.Module()
        self.mlp.lin1 = nn.Linear(width, config["mlp_dim"])
        self.mlp.lin2 = nn.Linear(config["mlp_dim"], width)
        self.activate = ACT2FN[config["hidden_act"]]

    def _attend(self, grid):
        window = self.local_window
        if not window:
            return self.attn(grid)
        batch, height, width, channels = grid.shape
        pad_height, pad_width = -height % window, -width % window
        tile_rows, tile_cols = (height + pad_height) // window, (width + pad_width) // window
        grid = F.pad(grid, (0, 0, 0, pad_width, 0, pad_height))
        tiles = grid.reshape(batch, tile_rows, window, tile_cols, window, channels).transpose(2, 3)
        attended = self.attn(tiles.reshape(-1, window, window, channels))
        grid = attended.reshape(batch, tile_rows, tile_cols, window, window, channels).transpose(2, 3)
        grid = grid.reshape(batch, height + pad_height, width + pad_width, channels)
        return grid[:, :height, :width]

    def forward(self, grid):
        grid = grid + self._attend(self.layer_norm1(grid))
        return grid + self.mlp.lin2(self.activate(self.mlp.lin1(self.layer_norm2(grid))))


class _ChannelNorm(nn.LayerNorm):
    def forward(self, pixels):
        return super().forward(pixels.movedim(1, -1)).movedim(-1, 1)


class _PatchTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        depth = config["num_hidden_layers"]
        channels = config["output_channels"]
        side = config["image_size"] // config["patch_size"]
        self.patch_embed = nn.Module()
        patch = config["patch_size"]
        self.patch_embed.projection = nn.Conv2d(config["num_channels"], width, patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, side, side, width)) if config["use_abs_pos"] else None
        self.layers = nn.ModuleList(
            _GridBlock(config, side, 0 if index in config["global_attn_indexes"] else config["window_size"])
            for index in range(depth)
        )
        self.neck = nn.Module()
        self.neck.conv1 = nn.Conv2d(width, channels, 1, bias=False)
        self.neck.layer_norm1 = _ChannelNorm(channels, eps=1e-6)
        self.neck.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.neck.layer_norm2 = _ChannelNorm(channels, eps=1e-6)

    def forward(self, pixels):
        patch = self.patch_embed.projection
        grid = patch(pixels.to(patch.weight)).movedim(1, -1)
        if self.pos_embed is not None:
            positions = self.pos_embed
            if positions.shape[1:3] != grid.shape[1:3]:
                positions = F.interpolate(
                    positions.movedim(-1, 1).float(), size=grid.shape[1:3], mode="bicubic",
                    align_corners=False, antialias=True,
                ).movedim(1, -1).to(grid.dtype)
            grid = grid + positions
        for block in self.layers:
            grid = block(grid)
        neck = self.neck
        features = neck.layer_norm1(neck.conv1(grid.movedim(-1, 1)))
        return neck.layer_norm2(neck.conv2(features))


class _PatchProjector(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.conv_upsampler1 = nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1, bias=False)
        self.conv_upsampler2 = nn.Conv2d(2 * channels, width, 3, stride=2, padding=1, bias=False)
        self.multimodal_projector = nn.Linear(width, width)

    def forward(self, spatial_features):
        features = self.conv_upsampler2(self.conv_upsampler1(spatial_features))
        return self.multimodal_projector(features.flatten(2).transpose(1, 2))


def _vision_config(config, model_type="got_ocr2_vision", family="GOT-OCR2"):
    if config is not None and not isinstance(config, dict):
        raise ValueError(f"Expected a {family} vision configuration")
    vision = {
        "hidden_size": 768, "output_channels": 256, "num_hidden_layers": 12, "num_attention_heads": 12,
        "num_channels": 3, "image_size": 1024, "patch_size": 16, "hidden_act": "gelu", "layer_norm_eps": 1e-6,
        "qkv_bias": True, "use_abs_pos": True, "use_rel_pos": True, "window_size": 14,
        "global_attn_indexes": (2, 5, 8, 11), "mlp_dim": 3072, **(config or {}),
    }
    if vision.get("model_type") not in (None, "", model_type):
        raise ValueError(f"Expected a {family} vision configuration")
    for field in (
        "hidden_size", "output_channels", "num_hidden_layers", "num_attention_heads", "num_channels",
        "image_size", "patch_size", "mlp_dim",
    ):
        _positive_int(vision[field], f"vision_config.{field}")
    _positive_float(vision["layer_norm_eps"], "vision_config.layer_norm_eps")
    if vision["image_size"] % vision["patch_size"] or vision["hidden_size"] % vision["num_attention_heads"]:
        raise ValueError(f"{family} image and attention dimensions must divide into whole patches and heads")
    if type(vision["window_size"]) is not int or vision["window_size"] < 0:
        raise ValueError(f"{family} window_size must be a nonnegative integer")
    indexes = vision["global_attn_indexes"]
    if not isinstance(indexes, (list, tuple)) or any(type(index) is not int or index < 0 for index in indexes):
        raise ValueError(f"{family} global_attn_indexes must contain nonnegative integers")
    for field in ("qkv_bias", "use_abs_pos", "use_rel_pos"):
        if type(vision[field]) is not bool:
            raise ValueError(f"{family} {field} must be a boolean")
    if vision["hidden_act"] not in ACT2FN:
        raise ValueError(f"Unsupported {family} vision activation")
    return vision


class _GotOcr2Text(_UnpaddedCausalMask, StandaloneQwen2):
    pass


class StandaloneGotOcr2(_ImageTokenDecoder):
    """Run OCR decoding from normalized image patches and expanded prompt tokens."""

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "got_ocr2" or config.get("architectures") not in (
            None, [], ["GotOcr2ForConditionalGeneration"],
        ):
            raise ValueError("Expected GotOcr2ForConditionalGeneration")
        text_config = config.get("text_config")
        if text_config is not None and not isinstance(text_config, dict):
            raise ValueError("Expected a GOT-OCR2 text configuration")
        text = {
            "model_type": "qwen2", "hidden_size": 1024, "intermediate_size": 2816, "num_hidden_layers": 24,
            "num_attention_heads": 16, "num_key_value_heads": 16, "vocab_size": 151860, "rope_theta": 1000000.0,
            **(text_config or {}),
        }
        if text["model_type"] != "qwen2":
            raise ValueError("GOT-OCR2 requires a Qwen2 language model")
        self.config = dict(config)
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", True))
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.image_token_id = config.get("image_token_id", config.get("image_token_index", 151859))
        vocab = _positive_int(text["vocab_size"], "text_config.vocab_size")
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < vocab:
            raise ValueError("GOT-OCR2 image token ID must be within the decoder vocabulary")
        vision = _vision_config(config.get("vision_config"))
        self.pixel_shape = (vision["num_channels"], vision["image_size"], vision["image_size"])
        # The original HF config reports 576. The tower and processor use
        # two stride-two projections on a 64-by-64 grid, yielding 256.
        projected_side = (vision["image_size"] // vision["patch_size"] + 3) // 4
        self.tokens_per_image = projected_side ** 2
        self.model = nn.Module()
        self.model.vision_tower = _PatchTower(vision)
        self.model.multi_modal_projector = _PatchProjector(vision["output_channels"], text["hidden_size"])
        self._attach_decoder(text, _GotOcr2Text)

    def normalize_checkpoint_index(self, index):
        return _normalize_image_checkpoint_index(index)

    def media_embeddings(self, input_ids, pixel_values, **vision_options):
        if pixel_values is not None:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            if ((input_ids == self.image_token_id).sum(-1) % self.tokens_per_image).any():
                raise ValueError("Each GOT-OCR2 text row must reserve one complete placeholder group per image")
        return super().media_embeddings(input_ids, pixel_values, **vision_options)

    def get_image_features(self, pixel_values):
        if (
            not isinstance(pixel_values, torch.Tensor)
            or pixel_values.ndim != 4
            or not pixel_values.size(0)
            or tuple(pixel_values.shape[1:]) != self.pixel_shape
        ):
            raise ValueError(f"GOT-OCR2 pixel_values must have shape [images, {self.pixel_shape}]")
        # Encode one image at a time so the global score budget is independent
        # of the number of pages in an OCR request.
        tower = self.model.vision_tower
        projector = self.model.multi_modal_projector
        return torch.cat([projector(tower(frame)) for frame in pixel_values.split(1)])
