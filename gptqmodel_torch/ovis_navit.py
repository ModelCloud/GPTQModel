# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared NaViT and soft visual vocabularies for Ovis 2.5 and 2.6."""

from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import (
    CheckpointIndexView,
    TransposedCheckpointWeight,
    _ovis26_archive_norm,
    rename_checkpoint_keys,
    rename_checkpoint_prefixes,
)
from .llama import StandaloneQwen3, _positive_int
from .llava import _ImageTokenDecoder, _ModalPrefill, _VisionAttention, _VisionLayer
from .mixtral import normalize_expert_index
from .nn import apply_rotary
from .qwen2_vl import _segmented_vision_attention, _vision_grid, _vision_rotary, _window_groups
from .qwen3_moe import StandaloneQwen3Moe
from .qwen_hybrid import StandaloneQwenHybrid
from .visual_tokens import OVIS2_INDICATOR_IDS, OVIS2_PROMPT_SENTINELS, OVIS2_VISUAL_ATOM_ID


_DECODERS = {
    "ovis2_5": ("qwen3", StandaloneQwen3, {"Ovis2_5", "Ovis2_5ForConditionalGeneration"}),
    "ovis2_6_moe": ("qwen3_moe", StandaloneQwen3Moe, {"Ovis2_6_MoeForCausalLM"}),
    "ovis2_6_next": ("qwen3_next", StandaloneQwenHybrid, {"Ovis2_6_NextForCausalLM"}),
}
_VISION_PREFIX = "visual_tokenizer.vit.vision_model."
_VISUAL_TABLE = "model.multi_modal_projector.visual_embeddings_table.weight"
_BOUNDARIES = ("image_start_token_id", "image_end_token_id", "video_start_token_id", "video_end_token_id")
_MODALITIES = ("image", "video")
_VISION_DEFAULTS = {
    "hidden_size": 1152, "intermediate_size": 4304, "layers_hidden": 27, "attention_heads": 16,
    "patch_size": 16, "image_size": 512, "window_size": 112, "channels": 3, "patches": -1,
    "hidden_stride": 2, "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6,
    "preserve_original_pe": True, "use_rope": True, "temporal_patch_size": 1,
}


class _NaViTAttention(_VisionAttention):
    def forward(self, tokens, attention_mask=None):
        tables, lengths = attention_mask
        q, k, v = (value.reshape(tokens.size(0), self.heads, -1) for value in self.project_qkv(tokens))
        if tables is not None:
            q, k = (apply_rotary(value.float(), *tables).to(value.dtype) for value in (q, k))
        attended = _segmented_vision_attention(q, k, v, lengths)
        return self.out(attended.reshape_as(tokens))


class _NaViTLayer(_VisionLayer):
    attention_class = _NaViTAttention


class _NaViTEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        patch = _positive_int(config["patch_size"], "vision patch_size")
        channels = _positive_int(config["channels"], "vision num_channels")
        self.patch = patch
        self.channels = channels
        count = config["patches"]
        self.patch_embedding = (
            nn.Linear(channels * patch**2, width) if count > 0 else nn.Conv2d(channels, width, patch, stride=patch)
        )
        size = config["image_size"] // patch
        self.side = isqrt(count) if count > 0 else size
        if config["preserve_original_pe"]:
            if self.side < 1 or (count > 0 and self.side**2 != count):
                raise ValueError("Ovis requires a square learned position table")
            self.position_embedding = nn.Embedding(self.side**2, width)
        else:
            self.position_embedding = None

    def forward(self, pixels, grids):
        projection = self.patch_embedding
        if isinstance(projection, nn.Conv2d):
            pixels = pixels.reshape(-1, self.channels, self.patch, self.patch)
        x = projection(pixels.to(device=projection.weight.device, dtype=projection.weight.dtype)).flatten(1)
        if self.position_embedding is None:
            return x
        source = self.position_embedding.weight.T.reshape(1, -1, self.side, self.side)
        offsets = []
        for frames, height, width, coords in grids:
            resized = F.interpolate(source, size=(height, width), mode="bicubic", align_corners=False)
            positions = resized[0].permute(1, 2, 0)[coords[:, 0], coords[:, 1]]
            offsets.append(positions.repeat(frames, 1))
        return x + torch.cat(offsets)


class _NaViT(nn.Module):
    def __init__(self, config, post_norm):
        super().__init__()
        width = _positive_int(config["hidden_size"], "vision hidden_size")
        heads = _positive_int(config["attention_heads"], "vision num_attention_heads")
        count = _positive_int(config["layers_hidden"], "vision num_hidden_layers")
        self.head_dim = width // heads
        self.merge = _positive_int(config["hidden_stride"], "vision hidden_stride")
        self.window = config["window_size"] // (_positive_int(config["patch_size"], "vision patch_size") * self.merge)
        if width % heads or self.head_dim % 4 or self.window < 1 or config["temporal_patch_size"] != 1:
            raise ValueError("Invalid Ovis NaViT head, window, or temporal patch geometry")
        self.rope = config["use_rope"]
        self.theta = (config.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        full = config.get("fullatt_block_indexes")
        if isinstance(full, str):
            full = [int(value) for value in full.split("|")]
        if full is not None and any(type(i) is not int or not 0 <= i < count for i in full):
            raise ValueError("Ovis full-attention block index is outside the vision tower")
        self.full = frozenset(range(count) if full is None else full)
        self.embeddings = _NaViTEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_NaViTLayer(config) for _ in range(count))
        # Preserve the checkpoint-owned norm. The visual vocabulary reads the
        # unnormalized trunk features, including when the norm is stored.
        if post_norm:
            self.final_layernorm = nn.LayerNorm(width, eps=config["layer_norm_eps"])

    def forward(self, pixels, grid):
        embedding = self.embeddings
        expected = embedding.channels * embedding.patch**2
        if pixels.ndim != 2 or pixels.size(1) != expected:
            raise ValueError("Ovis pixel_values must contain flattened patches")
        device = embedding.patch_embedding.weight.device
        grids = list(_vision_grid(grid, self.merge, device, patch_count=pixels.size(0)))
        x = embedding(pixels, grids)
        frame_lengths, windows = [], []
        offset = 0
        for frames, height, width, _ in grids:
            frame_lengths.extend([height * width] * frames)
            rows, cols = height // self.merge, width // self.merge
            windows.extend(_window_groups(frames, rows, cols, self.window, offset, device))
            offset += frames * rows * cols
        area = self.merge**2
        window_lengths = [window.numel() * area for window in windows]
        order = torch.cat(windows)

        def reorder(value):
            return value.reshape(-1, area, value.size(-1))[order].flatten(0, 1)

        x = reorder(x)
        tables = None
        if self.rope:
            coords = torch.cat([coords.repeat(frames, 1) for frames, _, _, coords in grids])
            tables = _vision_rotary(reorder(coords), self.head_dim, self.theta)
        for index, layer in enumerate(self.encoder.layers):
            lengths = frame_lengths if index in self.full else window_lengths
            x = layer(x, (tables, lengths))
        return x.reshape(order.numel(), -1)[torch.argsort(order, stable=True)]


class _VisualTokenizer(nn.Module):
    def __init__(self, vision, vocabulary, post_norm):
        super().__init__()
        self.vit = nn.Module()
        self.vit.vision_model = _NaViT(vision, post_norm)
        atoms = vocabulary - len(OVIS2_INDICATOR_IDS)
        self.head = nn.Sequential(
            nn.Linear(vision["hidden_size"] * vision["hidden_stride"]**2, atoms, bias=False),
            nn.LayerNorm(atoms),
        )

    def forward(self, pixels, grid):
        scores = self.head(self.vit.vision_model(pixels, grid))
        return F.pad(scores.softmax(-1, dtype=torch.float32).to(scores.dtype), (0, len(OVIS2_INDICATOR_IDS)))


class _OvisPrefill(_ModalPrefill):
    def valid_prompt_token(self, token, vocab_size):
        return token in OVIS2_PROMPT_SENTINELS


class StandaloneOvisNaViT(_ImageTokenDecoder):
    """Ovis2.5 and Ovis2.6 text and prepared-media generation."""

    vision_options = frozenset({"grid_thws", "image_grid_thw", "video_grid_thw", "pixel_values_videos"})
    prefill_class = _OvisPrefill
    tied_embedding_key = "llm.model.token_embedding.weight"
    tied_head_key = "llm.lm_head.weight"

    def __init__(self, config, *, post_norm=True):
        super().__init__()
        self.config = config
        family = config["model_type"]
        text_type, decoder, architectures = _DECODERS[family]
        arch = config.get("architectures")
        if arch and (len(arch) != 1 or arch[0] not in architectures):
            raise ValueError(f"Unsupported {family} architecture")
        native = "text_config" in config or "vision_config" in config
        if native and (family != "ovis2_5" or "llm_config" in config or "vit_config" in config):
            raise ValueError("Unsupported Ovis combination of text and vision schemas")
        self.native_media = native
        text = dict(config["text_config" if native else "llm_config"])
        if text.get("model_type", text_type) != text_type:
            raise ValueError(f"{family} requires its matching {text_type} decoder")
        text.update(model_type=text_type, quantization_config=config.get("quantization_config"))
        if native:
            text["tie_word_embeddings"] = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        self.llm = decoder(text)
        self.tied_weights = self.llm.config.get("tie_word_embeddings", False)
        self._text_forward = self.llm.forward
        self._text_dispatch = self.llm.continuous_dispatch
        width = text["hidden_size"]
        if config.get("hidden_size", width) != width:
            raise ValueError("Ovis visual and text embedding widths must match")
        vision = _VISION_DEFAULTS | config["vision_config" if native else "vit_config"]
        if native:
            vision["hidden_stride"] = vision.get("spatial_merge_size", 2)
            types = vision.get("layer_types")
            if types is not None:
                if len(types) != vision["layers_hidden"] or set(types) - {"full_attention", "window_attention"}:
                    raise ValueError("Ovis vision requires a full or window attention type per layer")
                vision["fullatt_block_indexes"] = [i for i, kind in enumerate(types) if kind == "full_attention"]
            if vision.get("visual_indicator_tokens", 4) != 4:
                raise ValueError("Ovis requires four visual indicator rows")
        vocabulary = _positive_int(vision.get("vocab", config.get("visual_vocab_size", 65536)), "visual vocab_size")
        if vocabulary <= len(OVIS2_INDICATOR_IDS):
            raise ValueError("Ovis visual vocabulary requires at least one visual atom")
        self.visual_tokenizer = _VisualTokenizer(vision, vocabulary, post_norm)
        self.vte = nn.Embedding(vocabulary, width)
        media_defaults = (151655, 151656, 151670, 151671, 151672, 151673)
        fields = ("image_token_id", "video_token_id", *_BOUNDARIES)
        self.media_ids = {key: config.get(key, value) for key, value in zip(fields, media_defaults, strict=True)}
        self.eval()

    @classmethod
    def from_dense_index(cls, config, index):
        keys = index.keys()
        post_norm = any(
            prefix + name + "." + field in keys
            for prefix in (_VISION_PREFIX, "model.vision_tower.") for field in ("weight", "bias")
            for name in ("post_layernorm", "final_layernorm", "post_attention_layernorm")
        )
        # Only the 2.6 MoE release has an optional final vision norm.
        return cls(config, post_norm=post_norm or config["model_type"] != "ovis2_6_moe")

    from_packed_index = from_dense_index

    def normalize_checkpoint_index(self, index):
        names = (
            ("model.language_model.", "llm.model."),
            ("lm_head.", "llm.lm_head."),
            ("model.vision_tower.layers.", _VISION_PREFIX + "encoder.layers."),
            ("model.vision_tower.", _VISION_PREFIX),
            ("model.multi_modal_projector.visual_tokenizer.linear.", "visual_tokenizer.head.0."),
            ("model.multi_modal_projector.visual_tokenizer.norm.", "visual_tokenizer.head.1."),
        )
        index = rename_checkpoint_prefixes(index, names, "Ovis")
        index = rename_checkpoint_keys(
            index,
            lambda name: name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
            if name.startswith(_VISION_PREFIX) else name,
            "Ovis vision MLP",
        )
        if _VISUAL_TABLE in index.refs:
            refs = dict(index.refs)
            if "vte.weight" in refs:
                raise ValueError("Checkpoint contains both Ovis visual vocabulary layouts")
            refs["vte.weight"] = TransposedCheckpointWeight("vte.weight", refs.pop(_VISUAL_TABLE))
            index = CheckpointIndexView(refs)
        text = self.llm.config
        experts = text.get("local_experts", text.get("experts", 0))
        if experts:
            index = normalize_expert_index(
                index, experts, text["hidden_size"], text["moe_intermediate_size"],
                "Ovis", layers="llm.model.layers",
            )
        return index

    def allows_nonfinite_dense(self, name, value):
        # Both Ovis2.6 releases store some non-finite entries in this unused
        # post-normalization branch. Preserve those archival tensor bytes.
        return self.config["model_type"] in ("ovis2_6_moe", "ovis2_6_next") and _ovis26_archive_norm(
            name, value.shape, value.dtype
        )

    def get_input_embeddings(self):
        return self.llm.model.token_embedding

    def media_embeddings(
        self, input_ids, pixel_values, *, grid_thws=None, image_grid_thw=None,
        pixel_values_videos=None, video_grid_thw=None,
    ):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        negative = input_ids < 0
        has_negative = bool(negative.any())
        grouped = self.native_media or any(value is not None for value in (image_grid_thw, pixel_values_videos, video_grid_thw))
        if grouped and (grid_thws is not None or has_negative):
            raise ValueError("Ovis positive media markers require separate image and video grids")
        if has_negative and not torch.isin(input_ids[negative], input_ids.new_tensor(OVIS2_PROMPT_SENTINELS)).all():
            raise ValueError("Unexpanded or unknown Ovis visual placeholder")
        if grouped:
            media = tuple(zip(_MODALITIES, (pixel_values, pixel_values_videos), (image_grid_thw, video_grid_thw), strict=True))
            boundaries = tuple(self.media_ids[key] for key in _BOUNDARIES)
        else:
            media = (("visual", pixel_values, grid_thws),)
            boundaries = OVIS2_INDICATOR_IDS
        if any((pixels is None) != (grid is None) for _, pixels, grid in media):
            raise ValueError("Ovis pixels and corresponding grids must be supplied together")
        if all(pixels is None for _, pixels, _ in media):
            if has_negative:
                raise ValueError("Ovis visual placeholders require prepared media")
            return None
        embeds = self.get_input_embeddings()(input_ids.masked_fill(negative, 0))
        for kind, pixels, grid in media:
            marker = OVIS2_VISUAL_ATOM_ID if kind == "visual" else self.media_ids[kind + "_token_id"]
            slots = input_ids == marker
            if pixels is None:
                if slots.any():
                    raise ValueError(f"Ovis {kind} placeholders require prepared media")
                continue
            tokens = self.visual_tokenizer(pixels, grid)
            features = tokens @ self.vte.weight
            area = self.visual_tokenizer.vit.vision_model.merge**2
            self.validate_media_groups(slots, [time * height * width // area for time, height, width in grid.tolist()],
                                       f"Ovis {kind} grids must match each prompt row")
            embeds = self.merge_features(embeds, slots, features, modality=kind)
        indicators = self.vte.weight[-len(_BOUNDARIES):].to(embeds)
        for marker, indicator in zip(boundaries, indicators, strict=True):
            embeds = torch.where((input_ids == marker).unsqueeze(-1), indicator, embeds)
        return embeds
