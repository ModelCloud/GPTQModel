# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy MiniCPM-V prepared media and packed Llama or Qwen decoding."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .deepseek_vl import _SiglipEncoder
from .llama import StandaloneQwen2, StandaloneQwen3, _LlamaBackbone, _positive_int
from .llava import _ImageTokenDecoder
from .minicpm import StandaloneMiniCPM
from .minicpmv_resampler import Resampler
from .minicpmv_vision import strip_position_ids
from .tile_encoder import FusedPatchEncoder, tile_checkpoint_name
from .vision_patches import pack_image_tiles


_DECODERS = {
    1.0: StandaloneMiniCPM, 2.0: StandaloneMiniCPM, 2.5: _LlamaBackbone,
    2.6: StandaloneQwen2, 4.0: _LlamaBackbone, 4.5: StandaloneQwen3,
}
_ORIGINAL_VISION_ENCODER = "vit_so400m_patch14_siglip_384.webli"
_VISION_DEFAULTS = {
    "hidden_size": 1152,
    "image_size": 980,
    "intermediate_size": 4304,
    "attention_heads": 16,
    "layers_hidden": 27,
    "patch_size": 14,
    "channels": 3,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
}


def _minicpmv_version(config):
    version = config.get("version")
    if version is None and config.get("vision_encoder") == _ORIGINAL_VISION_ENCODER and "scale_depth" in config:
        return 2.0 if config.get("slice_mode") else 1.0
    try:
        return float(version)
    except (TypeError, ValueError):
        return None


def _original_vision(config):
    if config.get("vision_encoder", _ORIGINAL_VISION_ENCODER) != _ORIGINAL_VISION_ENCODER:
        raise ValueError("Original MiniCPM-V requires the SigLIP SO400M/14 vision encoder")
    options = config.get("legacy_vision_config") or {}
    return {
        "image_size": _positive_int(options.get("img_size", 384), "vision img_size"),
        "width": _positive_int(options.get("embed_dim", 1152), "vision embed_dim"),
        "heads": _positive_int(options.get("attention_heads", 16), "vision num_heads"),
        "layers": _positive_int(options.get("layers_hidden", 27), "vision depth") - int(
            config.get("drop_vision_last_layer", True)
        ),
        "patch_size": 14,
        "mlp_ratio": options.get("mlp_ratio", 3.7362),
        "global_pool": "",
    }


class _StripEncoder(_SiglipEncoder):
    def encode_strips(self, pixels, mask, target_sizes):
        patch = self.embeddings.patch_embedding
        tokens = patch(pixels.to(patch.weight)).flatten(2).transpose(1, 2)
        positions = strip_position_ids(mask, self.size[0] // patch.kernel_size[0], target_sizes)
        tokens = tokens + self.embeddings.position_embedding(positions)
        return self.encode_tokens(tokens, mask.flatten(1)[:, None, None, :])


def prompt_media_indices(bounds, length, modality):
    indices = []
    for start, end in bounds:
        start, end = int(start), int(end)
        if not 0 <= start < end <= length:
            raise ValueError(f"{modality} bounds must lie inside the text prompt")
        indices.extend(range(start, end))
    if len(indices) != len(set(indices)):
        raise ValueError(f"{modality} bounds must select distinct positions")
    return indices


class StandaloneMiniCPMV(_ImageTokenDecoder):
    family = "minicpmv"
    checkpoint_architecture = "MiniCPMV"
    decoder_classes = _DECODERS
    version_error = "Standalone MiniCPM-V requires version 1.0, 2.0, 2.5, 2.6, 4.0, or 4.5"
    vision_options = frozenset({"tgt_sizes", "image_bound", "temporal_ids"})
    tied_embedding_key = "llm.model.token_embedding.weight"
    tied_head_key = "llm.lm_head.weight"
    activation_dtype_key = tied_embedding_key

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], [self.checkpoint_architecture],
        ):
            raise ValueError(f"Expected {self.checkpoint_architecture}")
        version = _minicpmv_version(config)
        if version not in self.decoder_classes:
            raise ValueError(self.version_error)
        self.config = config
        self.vpm = None
        self.version = version
        self.query_num = _positive_int(config.get("query_num", 64), "query_num")
        self.vision_batch_size = _positive_int(config.get("vision_batch_size", 16), "vision_batch_size")
        self.batch_vision_input = config.get("batch_vision_input", True)
        decoder = self.decoder_classes[version]
        text = {key: value for key, value in config.items() if key not in ("architectures", "vision_config")}
        text["model_type"] = decoder.family
        self.llm = decoder(text)
        self._text_forward = self.llm.forward
        self._text_dispatch = self.llm.continuous_dispatch
        self._build_vision(config, text["hidden_size"])
        self.eval()

    def _build_vision(self, config, text_width):
        if self.version < 2.5:
            vision = _original_vision(config)
            self.vpm = FusedPatchEncoder(vision, resize_positions=True, hidden_act="gelu")
            vision_width = vision["width"]
        else:
            vision = _VISION_DEFAULTS | (config.get("vision_config") or {})
            count = _positive_int(vision["layers_hidden"], "vision num_hidden_layers")
            vision["layers_hidden"] = count - int(config.get("drop_vision_last_layer", True))
            vision["vision_use_head"] = False
            self.vpm = _StripEncoder(vision)
            vision_width = vision["hidden_size"]
        self.resampler = Resampler(SimpleNamespace(
            hidden_size=text_width, query_num=self.query_num, version=self.version,
            batch_3d_resampler=config.get("batch_3d_resampler", True),
        ), vision_width)

    def get_input_embeddings(self):
        return self.llm.token_embedding

    def normalize_checkpoint_index(self, index):
        if self.version >= 2.5:
            return rename_checkpoint_keys(
                index,
                lambda key: key.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
                if key.startswith("vpm.") else key,
                "MiniCPM-V vision MLP",
            )
        return rename_checkpoint_keys(index, lambda key: tile_checkpoint_name(key, "vpm.blocks."), "MiniCPM-V")

    def checkpoint_export_key(self, name):
        return tile_checkpoint_name(name, "vpm.blocks.", export=True)

    def prepare_tiles(self, tiles):
        """Pack one prompt's already resized and normalized CHW image tiles."""
        if self.version < 2.5:
            return {"pixel_values": [list(tiles)]}
        patch = self.vpm.embeddings.patch_embedding.kernel_size
        packed, sizes = pack_image_tiles(tiles, patch)
        return {
            "pixel_values": [list(packed[0].split((sizes.prod(-1) * patch[1]).tolist(), dim=-1))],
            "tgt_sizes": [sizes],
        }

    def _encode_original_tiles(self, pixels):
        patch = self.vpm.patch_embed.proj
        features = []
        for image in pixels:
            if not torch.is_tensor(image) or image.ndim != 3 or image.size(0) != patch.in_channels:
                raise ValueError("Original MiniCPM-V expects CHW image tiles")
            sizes = tuple(zip(image.shape[-2:], patch.kernel_size, strict=True))
            if any(size < step or size % step for size, step in sizes):
                raise ValueError("Original MiniCPM-V image tiles require complete patches")
            if self.version == 1.0 and image.size(-2) != image.size(-1):
                raise ValueError("Original MiniCPM-V expects square image tiles")
            grid = torch.tensor([[size // step for size, step in sizes]], dtype=torch.int32, device="cpu")
            features.append(self.resampler(self.vpm(image.unsqueeze(0)), grid))
        return torch.cat(features)

    def _encode_tiles(self, pixels, sizes, temporal_ids):
        patch = self.vpm.embeddings.patch_embedding
        height, width = patch.kernel_size
        sizes = torch.as_tensor(sizes, device="cpu")
        if (
            sizes.shape != (len(pixels), 2)
            or sizes.dtype not in (torch.int32, torch.int64)
            or (sizes <= 0).any()
        ):
            raise ValueError("tgt_sizes must contain a positive integer grid for every image tile")
        lengths = sizes.prod(-1)
        if any(
            not torch.is_tensor(px) or px.shape != (patch.in_channels, height, width * length)
            for px, length in zip(pixels, lengths.tolist(), strict=True)
        ):
            raise ValueError("Image patch strips must match their target grids")
        # Version 2.5 sees a one-row position grid, and its batched encoder
        # attends to padding up to the largest tile in the full request.
        flat_grid = self.version == 2.5
        if flat_grid and not self.batch_vision_input:
            return torch.cat([
                self.resampler(self.vpm.encode_strips(
                    px[None], torch.ones(1, 1, length, dtype=torch.bool, device=self.device), None,
                ), grid[None])
                for px, length, grid in zip(pixels, lengths.tolist(), sizes, strict=True)
            ])
        max_length = lengths.max().item()
        pixels = torch.stack([F.pad(px.to(patch.weight), (0, (max_length - length) * width))
                              for px, length in zip(pixels, lengths.tolist(), strict=True)])
        valid = torch.arange(max_length, device=pixels.device)[None, None, :] < lengths.to(pixels.device)[:, None, None]
        if flat_grid:
            valid = torch.ones_like(valid)
        encoded = []
        for start in range(0, len(pixels), self.vision_batch_size):
            stop = start + self.vision_batch_size
            encoded.append(self.vpm.encode_strips(
                pixels[start:stop], valid[start:stop], None if flat_grid else sizes[start:stop],
            ))
        return self.resampler(torch.cat(encoded), sizes, temporal_ids)

    def media_embeddings(self, input_ids, pixel_values, *, tgt_sizes=None, image_bound=None, temporal_ids=None):
        if pixel_values is None:
            if any(value is not None for value in (tgt_sizes, image_bound, temporal_ids)):
                raise ValueError("MiniCPM-V media metadata requires pixel_values")
            return None
        original = self.version < 2.5
        if original and tgt_sizes is None:
            tgt_sizes = [None] * len(pixel_values)
        if (
            input_ids.ndim != 2
            or tgt_sizes is None
            or image_bound is None
            or not len(pixel_values) == len(tgt_sizes) == len(image_bound) == input_ids.size(0)
            or (temporal_ids is not None and len(temporal_ids) != input_ids.size(0))
        ):
            raise ValueError("Supply one pixel_values, tgt_sizes, and image_bound row per text prompt")
        embeds = self.llm.embed(input_ids)
        if temporal_ids is None:
            temporal_ids = [None] * len(pixel_values)
        for row, (pixels, sizes, bounds, time) in enumerate(zip(
            pixel_values, tgt_sizes, image_bound, temporal_ids, strict=True,
        )):
            if not len(pixels) and not len(bounds):
                continue
            indices = prompt_media_indices(bounds, input_ids.size(1), "Image")
            if not len(pixels):
                raise ValueError("Image bounds must select exactly one position for every resampled query")
            features = self._encode_original_tiles(pixels) if original else self._encode_tiles(pixels, sizes, time)
            features = features.flatten(0, 1)
            if len(indices) != features.size(0):
                raise ValueError("Image bounds must select exactly one position for every resampled query")
            embeds[row, indices] = features.to(embeds)
        return embeds
