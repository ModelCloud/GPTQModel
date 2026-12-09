# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite Docling V2 generation from prepared tiles and token IDs."""

import torch
from torch import nn
from torch.nn import functional as F

from .deepseek_vl import _SiglipEncoder
from .granite import StandaloneGranite
from .llama import _positive_int
from .llava import _ImageTokenDecoder
from .qwen3_vl import DeepStackDecoder
from .vision_patches import merge_square_patches


class _DoclingText(StandaloneGranite):
    run_layers = DeepStackDecoder.run_layers


class _DeepStackMerger(nn.Module):
    def __init__(self, input_width, text_width):
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_width)
        self.linear_1 = nn.Linear(input_width, text_width)
        self.linear_2 = nn.Linear(text_width, text_width)

    def forward(self, tiles):
        return self.linear_2(F.gelu(self.linear_1(self.layer_norm(tiles))))


class _TileProjection(nn.Module):
    def __init__(self, vision_width, text_width, grid_side, scale, count):
        super().__init__()
        self.scale = scale
        self.side = grid_side // scale
        input_width = vision_width * scale**2
        self.projection = nn.Linear(input_width, text_width, bias=False)
        self.deepstack_mergers = nn.ModuleList(_DeepStackMerger(input_width, text_width) for _ in range(count))
        self.register_buffer("positions", self._positions(self.projection.weight.device), persistent=False)

    def _positions(self, device):
        quarter = self.projection.out_features // 4
        axis = torch.arange(self.side, device=device, dtype=torch.float64)
        frequencies = 10000 ** (-torch.arange(quarter, device=device, dtype=torch.float64) / quarter)
        angles = axis[:, None] * frequencies
        basis = torch.cat((angles.sin(), angles.cos()), dim=-1)
        columns = basis.expand(self.side, -1, -1)
        rows = basis[:, None].expand(-1, self.side, -1)
        return torch.cat((columns, rows), dim=-1).flatten(0, 1).float()

    def forward(self, patches, intermediate):
        projected = self.projection(merge_square_patches(patches, self.scale))
        residuals = [
            merger(merge_square_patches(tokens, self.scale)).flatten(0, 1)
            for merger, tokens in zip(self.deepstack_mergers, intermediate, strict=True)
        ]
        return projected + self.positions.to(projected), residuals


class _DoclingConnector(nn.Module):
    def __init__(self, vision_width, text_width, grid_side, scale, layer_count, fine):
        super().__init__()
        self.ln_in = nn.LayerNorm(vision_width)
        self.coarse = _TileProjection(vision_width, text_width, grid_side, scale, layer_count)
        self.fine = _TileProjection(vision_width, text_width, grid_side, scale // 2, layer_count) if fine else None
        self.ln_mid = nn.LayerNorm(text_width)
        self.mlp_fc2 = nn.Linear(text_width, text_width, bias=False)
        self.ln_out = nn.LayerNorm(text_width)

    def forward(self, features, intermediate, path):
        projected, residuals = path(self.ln_in(features), intermediate)
        tiles = self.ln_out(self.mlp_fc2(F.gelu(self.ln_mid(projected))))
        return tiles.flatten(0, 1), residuals


class _DensityRouter(nn.Module):
    def __init__(self, vision_width, router_width):
        super().__init__()
        self.att = nn.Linear(vision_width, 1)
        self.norm = nn.LayerNorm(vision_width)
        self.fc1 = nn.Linear(vision_width, router_width)
        self.fc2 = nn.Linear(router_width, 1)

    def forward(self, features, counts):
        scores = self.att(features).softmax(dim=1)
        tiles = (features * scores).sum(1)
        pages = torch.stack([row.sum(0) / max(n, 1) for row, n in zip(tiles.split(counts), counts, strict=True)])
        return self.fc2(F.gelu(self.fc1(self.norm(pages)))).squeeze(-1)


class StandaloneGraniteDocling(_ImageTokenDecoder):
    text_backbone_name = "text_model"
    tied_embedding_key = "model.text_model.embed_tokens.weight"
    auxiliary_tensor_prefixes = ("mtp.",)
    vision_options = frozenset({"pixel_attention_mask", "tile_fine_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "granite_docling" or config.get("architectures") not in (
            None, [], ["GraniteDoclingForConditionalGeneration"],
        ):
            raise ValueError("Expected GraniteDoclingForConditionalGeneration")
        vision = config.get("vision_config")
        text = config.get("text_config")
        if (
            not isinstance(vision, dict)
            or vision.get("model_type", "granite_docling_vision") != "granite_docling_vision"
            or not isinstance(text, dict)
            or text.get("model_type", "granite_docling_text") != "granite_docling_text"
        ):
            raise ValueError("Granite Docling requires its nested vision and text configurations")
        self.config = dict(config)
        self.tied_weights = config.get("tie_word_embeddings", True)
        self.image_token_id = config.get("image_token_id", 100337)
        text = {
            **text, "model_type": "granite", "tie_word_embeddings": self.tied_weights,
            "quantization_config": config.get("quantization_config"),
        }
        width = _positive_int(text.get("hidden_size"), "text_config.hidden_size")
        vocabulary = _positive_int(text.get("vocab_size"), "text_config.vocab_size")
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < vocabulary:
            raise ValueError("image_token_id must be in the decoder vocabulary")
        if vision.get("out_hidden_size", width) != width or width % 4:
            raise ValueError("The connector and decoder widths must match and be divisible by four")
        image_size = _positive_int(vision.get("image_size"), "vision_config.image_size")
        patch_size = _positive_int(vision.get("patch_size"), "vision_config.patch_size")
        scale = _positive_int(vision.get("scale_factor"), "vision_config.scale_factor")
        fine = vision.get("use_fine_route", True)
        grid = image_size // patch_size
        if image_size % patch_size or not grid or grid % scale or (fine and scale % 2):
            raise ValueError("The chosen routes must divide the prepared tile patch grid")
        indexes = vision.get("deepstack_visual_indexes", [3, 7, 10])
        vision_depth = _positive_int(vision.get("num_hidden_layers"), "vision_config.num_hidden_layers")
        text_depth = _positive_int(text.get("num_hidden_layers"), "text_config.num_hidden_layers")
        if (
            not isinstance(indexes, (tuple, list))
            or len(indexes) > text_depth
            or any(type(i) is not int or not 0 <= i < vision_depth for i in indexes)
            or list(indexes) != sorted(set(indexes))
        ):
            raise ValueError("DeepStack indexes must be ordered unique vision layers with text destinations")
        self.deepstack_layers = frozenset(indexes)
        vision_width = _positive_int(vision.get("hidden_size"), "vision_config.hidden_size")
        self.model = nn.Module()
        self.model.vision_model = _SiglipEncoder({
            "num_channels": 3, "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6,
            **vision, "vision_use_head": False,
        })
        self.model.vision_model.connector = _DoclingConnector(vision_width, width, grid, scale, len(indexes), fine)
        router = config.get("density_router_hidden_size")
        self.model.density_router = (
            _DensityRouter(vision_width, _positive_int(router, "density_router_hidden_size")) if router is not None else None
        )
        self._attach_decoder(text, _DoclingText)

    def initialize_runtime_buffers(self, device):
        connector = self.model.vision_model.connector
        for path in (connector.coarse, connector.fine):
            if path is not None:
                path.positions = path._positions(device)

    def _tiles(self, pixel_values, pixel_attention_mask):
        if pixel_values.ndim != 5 or not pixel_values.size(0) or not pixel_values.size(1):
            raise ValueError("Expected pixel_values with shape [batch, tiles, channels, height, width]")
        if pixel_attention_mask is None:
            pixel_attention_mask = torch.ones(pixel_values.shape[:2], dtype=torch.bool, device=pixel_values.device)
        elif pixel_attention_mask.shape != pixel_values.shape[:2]:
            raise ValueError("pixel_attention_mask must cover the tile slots in each row")
        keep = pixel_attention_mask.bool()
        counts = keep.sum(-1).tolist()
        if not any(counts):
            raise ValueError("At least one prepared tile is required")
        return pixel_values[keep], counts

    def predict_fine_route(self, pixel_values, pixel_attention_mask=None):
        router = self.model.density_router
        if router is None:
            raise ValueError("This Granite Docling checkpoint has no density router")
        tiles, counts = self._tiles(pixel_values, pixel_attention_mask)
        logits = router(self.model.vision_model(tiles), counts)
        needs_fine = logits.sigmoid() > self.config.get("density_router_threshold", 0.4)
        return needs_fine & torch.as_tensor(counts, device=logits.device).ne(0)

    def get_image_features(self, pixel_values, pixel_attention_mask=None, tile_fine_mask=None):
        tiles, counts = self._tiles(pixel_values, pixel_attention_mask)
        tower = self.model.vision_model
        connector = tower.connector
        path = connector.coarse if tile_fine_mask is None else connector.fine
        if path is None:
            raise ValueError("This Granite Docling checkpoint has no fine connector")
        if tile_fine_mask is not None and (
            tile_fine_mask.shape != (pixel_values.size(0),) or not tile_fine_mask.bool().all()
        ):
            raise ValueError("tile_fine_mask must select the fine route for every row in the prepared batch")
        features, intermediate = tower(tiles, feature_indices=self.deepstack_layers)
        projected, residuals = connector(features, intermediate, path)
        return projected, residuals, [n * path.side**2 for n in counts]

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        pixel_values=None, pixel_attention_mask=None, tile_fine_mask=None,
    ):
        args = {"position_ids": position_ids, "attention_mask": attention_mask, "cache": cache, "use_cache": use_cache}
        if pixel_values is None:
            if pixel_attention_mask is not None or tile_fine_mask is not None:
                raise ValueError("Tile masks require prepared pixel_values")
            return self._text_forward(input_ids, **args)
        if cache is not None and cache.get_seq_length():
            raise ValueError("Granite Docling tiles can only be supplied during prefill")
        if input_ids.ndim != 2 or input_ids.size(0) != pixel_values.size(0):
            raise ValueError("Text and tile batches must have matching rows")
        slots = input_ids == self.image_token_id
        features, intermediate, counts = self.get_image_features(pixel_values, pixel_attention_mask, tile_fine_mask)
        if counts != slots.sum(-1).tolist():
            raise ValueError("Every row must match its image placeholder count to its projected tile tokens")
        embeddings = self.merge_features(self.get_input_embeddings()(input_ids), slots, features)
        return self._text_forward(
            inputs_embeds=embeddings, visual_pos_masks=slots, deepstack_visual_embeds=intermediate, **args,
        )
