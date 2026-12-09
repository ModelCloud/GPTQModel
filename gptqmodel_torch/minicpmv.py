# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy MiniCPM-V prepared media and packed Llama or Qwen decoding."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .deepseek_vl import _SiglipEncoder
from .llama import StandaloneLlama, StandaloneQwen2, StandaloneQwen3, _positive_int
from .llava import _ImageTokenDecoder
from .minicpmv_resampler import Resampler
from .minicpmv_vision import strip_position_ids
from .vision_patches import pack_image_tiles


_DECODERS = {2.5: StandaloneLlama, 2.6: StandaloneQwen2, 4.0: StandaloneLlama, 4.5: StandaloneQwen3}
_VISION_DEFAULTS = {
    "hidden_size": 1152,
    "image_size": 980,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "num_hidden_layers": 27,
    "patch_size": 14,
    "num_channels": 3,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
}


class _StripEncoder(_SiglipEncoder):
    def encode_strips(self, pixels, mask, target_sizes):
        patch = self.embeddings.patch_embedding
        tokens = patch(pixels.to(patch.weight)).flatten(2).transpose(1, 2)
        positions = strip_position_ids(mask, self.size[0] // patch.kernel_size[0], target_sizes)
        tokens = tokens + self.embeddings.position_embedding(positions)
        return self.encode_tokens(tokens, mask.flatten(1)[:, None, None, :])


class StandaloneMiniCPMV(_ImageTokenDecoder):
    vision_options = frozenset({"tgt_sizes", "image_bound", "temporal_ids"})
    tied_embedding_key = "llm.model.embed_tokens.weight"
    tied_head_key = "llm.lm_head.weight"
    activation_dtype_key = tied_embedding_key

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "minicpmv" or config.get("architectures") not in (None, [], ["MiniCPMV"]):
            raise ValueError("Expected MiniCPMV")
        version = config.get("version")
        try:
            version = float(version)
        except (TypeError, ValueError):
            version = None
        if version not in _DECODERS:
            raise ValueError("Standalone MiniCPM-V requires version 2.5, 2.6, 4.0, or 4.5")
        self.config = config
        self.version = version
        self.query_num = _positive_int(config.get("query_num", 64), "query_num")
        self.vision_batch_size = _positive_int(config.get("vision_batch_size", 16), "vision_batch_size")
        self.batch_vision_input = config.get("batch_vision_input", True)
        decoder = _DECODERS[version]
        text = {key: value for key, value in config.items() if key not in ("architectures", "vision_config")}
        text["model_type"] = decoder.family
        self.llm = decoder(text)
        self._text_forward = self.llm.forward
        self._text_dispatch = self.llm.continuous_dispatch
        vision = _VISION_DEFAULTS | (config.get("vision_config") or {})
        count = _positive_int(vision["num_hidden_layers"], "vision num_hidden_layers")
        vision["num_hidden_layers"] = count - int(config.get("drop_vision_last_layer", True))
        vision["vision_use_head"] = False
        self.vpm = _StripEncoder(vision)
        self.resampler = Resampler(SimpleNamespace(
            hidden_size=text["hidden_size"], query_num=self.query_num, version=version,
            batch_3d_resampler=config.get("batch_3d_resampler", True),
        ), vision["hidden_size"])
        self.eval()

    def get_input_embeddings(self):
        return self.llm.token_embedding

    def prepare_tiles(self, tiles):
        """Pack one prompt's already resized and normalized CHW image tiles."""
        patch = self.vpm.embeddings.patch_embedding.kernel_size
        packed, sizes = pack_image_tiles(tiles, patch)
        return {
            "pixel_values": [list(packed[0].split((sizes.prod(-1) * patch[1]).tolist(), dim=-1))],
            "tgt_sizes": [sizes],
        }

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
        if (
            input_ids.ndim != 2
            or tgt_sizes is None
            or image_bound is None
            or not len(pixel_values) == len(tgt_sizes) == len(image_bound) == input_ids.size(0)
            or (temporal_ids is not None and len(temporal_ids) != input_ids.size(0))
        ):
            raise ValueError("Supply one pixel_values, tgt_sizes, and image_bound row per text prompt")
        embeds = self.get_input_embeddings()(input_ids)
        if temporal_ids is None:
            temporal_ids = [None] * len(pixel_values)
        for row, (pixels, sizes, bounds, time) in enumerate(zip(
            pixel_values, tgt_sizes, image_bound, temporal_ids, strict=True,
        )):
            if not len(pixels) and not len(bounds):
                continue
            indices = []
            for start, end in bounds:
                start, end = int(start), int(end)
                if not 0 <= start < end <= input_ids.size(1):
                    raise ValueError("Image bounds must lie inside the text prompt")
                indices.extend(range(start, end))
            if len(indices) != len(set(indices)) or not len(pixels):
                raise ValueError("Image bounds must select exactly one position for every resampled query")
            features = self._encode_tiles(pixels, sizes, time).flatten(0, 1)
            if len(indices) != features.size(0):
                raise ValueError("Image bounds must select exactly one position for every resampled query")
            embeds[row, indices] = features.to(embeds)
        return embeds
