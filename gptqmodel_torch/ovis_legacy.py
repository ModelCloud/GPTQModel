# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ovis1.x and Ovis2 fixed-grid prepared media with packed language decoders."""

from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .checkpoint import _weight_map_digest, rename_checkpoint_keys
from .deepseek_vl import _SiglipEncoder
from .gemma import StandaloneGemma2
from .llama import StandaloneQwen2, _LlamaBackbone, _positive_int
from .llama_layers import GatedMLP, LlamaRMSNorm, gate_up_product
from .llava import _ClipVision, _ImageTokenDecoder, _ModalPrefill, _ModalRequest, _VisionAttention
from .llava_config import clip_vision_config
from .vision_patches import merge_square_patches
from .visual_tokens import OVIS_IMAGE_ATOM_ID, OVIS_IMAGE_INDICATOR_IDS, OVIS_IMAGE_TOKEN_ID


_DECODERS = {"llama": _LlamaBackbone, "qwen2": StandaloneQwen2, "gemma2": StandaloneGemma2}
_GEMMA15_RELEASE_SHARD_MAP = "26b54ac1be5b93385ccd2ac90680c15f966567ee36b21a8912c18bdae9266ed0"
_LEGACY_TABLES = ("llm.model.embed_tokens.weight", "llm.lm_head.weight")
_LEGACY_VISION_PREFIX = "visual_tokenizer.backbone.vision_model."
_COMMUNITY_VISION_PREFIX = "model.vision_tower.transformer."

_AIM_DEFAULTS = {
    "hidden_size": 1024, "intermediate_size": 2816, "layers_hidden": 24, "attention_heads": 8,
    "channels": 3, "image_size": 224, "patch_size": 14, "rms_norm_eps": 1e-5, "hidden_act": "silu",
}
_SIGLIP_DEFAULTS = {
    "hidden_size": 768, "intermediate_size": 3072, "layers_hidden": 12, "attention_heads": 12,
    "channels": 3, "image_size": 224, "patch_size": 16, "layer_norm_eps": 1e-6,
    "hidden_act": "gelu_pytorch_tanh", "vision_use_head": True,
}


class _AIMAttention(_VisionAttention):
    output_projection_name = "proj"


class _AIMFeedForward(GatedMLP):
    """Released AIMv2 vision feed-forward spells the projections ``fc1``/``fc3``/``fc2``."""

    def __init__(self, hidden_size, intermediate_size, *, bias, linear, down_bias=None):
        nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.fc1 = linear(hidden_size, intermediate_size, bias=bias)
        self.fc3 = linear(hidden_size, intermediate_size, bias=bias)
        self.fc2 = linear(intermediate_size, hidden_size, bias=bias if down_bias is None else down_bias)

    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        gate = activation(self.fc1(x))
        up = self.fc3(x)
        return gate_up_product(gate, up, post_activation_limit=post_activation_limit)

    def forward(self, x, activation, *, post_activation_limit=None):
        return self.fc2(self._gate_up_product(x, activation, post_activation_limit=post_activation_limit))


class _AIMBlock(nn.Module):
    def __init__(self, config, community):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        attention = _VisionAttention if community else _AIMAttention
        feedforward = GatedMLP if community else _AIMFeedForward
        bias = config.get("use_bias", False)
        self.parts = ("attention", "ffn", "rms_norm1", "rms_norm2") if community else ("attn", "mlp", "norm_1", "norm_2")
        modules = (
            attention(config, qkv_bias=config.get("qkv_bias", False), fused_qkv=not community,
                      out_bias=bias and not community),
            feedforward(width, config["intermediate_size"], bias=config.get("mlp_bias", bias), linear=nn.Linear),
            LlamaRMSNorm(width, eps),
            LlamaRMSNorm(width, eps),
        )
        for name, module in zip(self.parts, modules, strict=True):
            self.add_module(name, module)
        self.activate = ACT2FN[config["hidden_act"]]

    def forward(self, tokens):
        attention, ffn, norm1, norm2 = (getattr(self, name) for name in self.parts)
        tokens = tokens + attention(norm1(tokens))
        return tokens + ffn(norm2(tokens), self.activate)


class _AIMEncoder(nn.Module):
    def __init__(self, config, community):
        super().__init__()
        width = config["hidden_size"]
        patch = config["patch_size"]
        count = (config["image_size"] // patch)**2
        projection = nn.Conv2d(config["channels"], width, patch, stride=patch)
        norm = LlamaRMSNorm(width, config["rms_norm_eps"])
        layers = nn.ModuleList(_AIMBlock(config, community) for _ in range(config["layers_hidden"]))
        final = LlamaRMSNorm(width, config["rms_norm_eps"])
        self.community = community
        if community:
            self.embeddings = nn.Module()
            self.embeddings.patch_embedding = projection
            self.embeddings.rms_norm = norm
            self.embeddings.position_embedding = nn.Embedding(count, width)
            self.encoder = nn.Module()
            self.encoder.layers = layers
            self.rms_norm = final
        else:
            self.preprocessor = nn.Module()
            self.preprocessor.patchifier = nn.Module()
            self.preprocessor.patchifier.proj = projection
            self.preprocessor.patchifier.norm = norm
            self.preprocessor.pos_embed = nn.Parameter(torch.empty(1, count, width))
            self.trunk = nn.Module()
            self.trunk.blocks = layers
            self.trunk.post_trunk_norm = final

    def forward(self, pixels):
        if self.community:
            embed = self.embeddings
            project, norm, position = embed.patch_embedding, embed.rms_norm, embed.position_embedding.weight
            layers = self.encoder.layers
        else:
            patch = self.preprocessor.patchifier
            project, norm, position = patch.proj, patch.norm, self.preprocessor.pos_embed
            layers = self.trunk.blocks
        tokens = norm(project(pixels.to(project.weight)).flatten(2).transpose(1, 2)) + position
        for block in layers:
            tokens = block(tokens)
        # Original Ovis2 passes the last block's unnormalized state to its vocabulary.
        return self.rms_norm(tokens) if self.community else tokens


def _tile_features(features, stride, *, pad):
    if stride == 1:
        return features
    side = isqrt(features.size(1))
    if side**2 != features.size(1):
        raise ValueError("Ovis visual stride requires a square patch grid")
    extra = -side % stride
    if extra and not pad:
        raise ValueError("Ovis vision grid is not divisible by the visual stride")
    if extra:
        features = F.pad(features.unflatten(1, (side, side)), (0, 0, 0, extra, 0, extra)).flatten(1, 2)
    return merge_square_patches(features, stride)


class _OvisVisualVocabulary(nn.Module):
    def __init__(self, options, vision, version, community):
        super().__init__()
        kind = vision["model_type"]
        self.size = _positive_int(vision["image_size"], "Ovis vision image_size")
        patch = _positive_int(vision["patch_size"], "Ovis vision patch_size")
        self.channels = _positive_int(vision["channels"], "Ovis vision num_channels")
        self.stride = _positive_int(options.get("hidden_stride", 1), "Ovis visual hidden_stride")
        self.booster = options.get("hd_booster")
        self.drop_cls = options.get("drop_cls_token", False) and kind == "clip_vision_model"
        self.partitioned = version in ("1.6", "2")
        self.mode = options.get("tokenize_function", "softmax")
        self.temperature = options.get("tau", 1.0)
        self.community = community
        self.vocab_size = _positive_int(options.get("vocab", 16384), "Ovis visual vocab_size")
        if community:
            self.indicators = options.get("visual_indicator_tokens", len(OVIS_IMAGE_INDICATOR_IDS))
        else:
            self.indicators = (len(OVIS_IMAGE_INDICATOR_IDS) if self.partitioned else
                               2 if options.get("use_indicators", False) else 0)
        side = self.size // patch
        if side < 1 or kind == "clip_vision_model" and self.stride != 1:
            raise ValueError("Invalid Ovis visual grid or stride")
        if self.booster not in (None, "s2wrapper", "s2wrapper-adaptive") or (self.booster and kind != "siglip_vision_model"):
            raise ValueError("Unsupported Ovis HD booster")
        if (
            self.mode not in ("softmax", "st_argmax", "gumbel_argmax")
            or type(self.indicators) is not int or not 0 <= self.indicators < self.vocab_size
        ):
            raise ValueError("Invalid Ovis visual vocabulary or selection function")
        self.patches_per_crop = ((side + self.stride - 1) // self.stride)**2
        if kind == "clip_vision_model" and not self.drop_cls:
            self.patches_per_crop += 1
        if not self.partitioned:
            self.patches_per_crop += self.indicators
        width = vision["hidden_size"] * self.stride**2 * (2 if self.booster else 1)
        head = nn.Linear(width, self.vocab_size - self.indicators, bias=False)
        norm = nn.LayerNorm(head.out_features)
        if community:
            self.transformer = _AIMEncoder(vision, True)
            self.head_linear = head
            self.head_norm = norm
        else:
            if kind == "aimv2":
                self.backbone = _AIMEncoder(vision, False)
            else:
                self.backbone = nn.Module()
                self.backbone.vision_model = _ClipVision(vision) if kind == "clip_vision_model" else _SiglipEncoder(vision)
            self.head = nn.Sequential(head, norm)

    def _encode(self, pixels):
        if self.community:
            return self.transformer(pixels)
        if isinstance(self.backbone, _AIMEncoder):
            return self.backbone(pixels)
        tower = self.backbone.vision_model
        if isinstance(tower, _ClipVision):
            values = tower(pixels, (-1,), False)
            return values[:, 1:] if self.drop_cls else values

        if not self.booster:
            return tower(pixels, feature_layer=-1)
        batch = pixels.size(0)
        adaptive = self.booster == "s2wrapper-adaptive"
        skipped = torch.isinf(pixels[:, -1, -1, -1]) if adaptive else None
        if adaptive:
            pixels = pixels.masked_fill(torch.isinf(pixels), 0)
        views = tower(pixels.reshape(-1, self.channels, self.size, self.size), feature_layer=-1)
        side, width = isqrt(views.size(1)), views.size(2)
        views = views.reshape(batch, 5, -1, width)
        crops = views[:, 1:].reshape(batch, 2, 2, side, side, width)
        spatial = crops.permute(0, 1, 3, 2, 4, 5).reshape(batch, 2 * side, 2 * side, width)
        reduced = F.avg_pool2d(spatial.permute(0, 3, 1, 2).float(), 2).flatten(2).transpose(1, 2).to(views)
        if skipped is not None:
            reduced = reduced.masked_fill(skipped[:, None, None], 0)
        return torch.cat((views[:, 0], reduced), dim=-1)

    def forward(self, pixels):
        channels = self.channels * (5 if self.booster else 1)
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (channels, self.size, self.size):
            raise ValueError(f"Ovis expects flattened crops of shape [crops, {channels}, {self.size}, {self.size}]")
        features = _tile_features(self._encode(pixels), self.stride, pad=self.partitioned)
        logits = self.head_norm(self.head_linear(features)) if self.community else self.head(features)
        if self.mode == "gumbel_argmax":
            scores = F.gumbel_softmax(logits, tau=self.temperature, hard=True)
        else:
            scores = logits.softmax(-1)
            if self.mode == "st_argmax":
                scores = F.one_hot(scores.argmax(-1), scores.size(-1)).to(scores)
        scores = F.pad(scores, (0, self.indicators))
        if not self.partitioned and self.indicators:
            bounds = scores.new_zeros(scores.size(0), 2, scores.size(-1))
            bounds[:, 0, -2] = bounds[:, 1, -1] = 1
            scores = torch.cat((bounds[:, :1], scores, bounds[:, 1:]), dim=1)
        return scores


@dataclass
class _OvisRequest(_ModalRequest):
    expanded_ids: torch.Tensor | None = None


class _LegacyOvisPrefill(_ModalPrefill):
    context_class = _OvisRequest

    def valid_prompt_token(self, token, vocab_size):
        return token == self.model.atom or token in self.model.indicators

    def prepare_prompt(self, tokens, context):
        if self.model.community:
            return tokens
        model = self.model
        ids = torch.tensor([tokens], device=model.device)
        supplied = context.inputs.get("input_ids")
        if supplied is not None and not torch.equal(torch.as_tensor(supplied, device=ids.device).reshape(1, -1), ids):
            raise ValueError("Processor input_ids differ from the submitted prompt")
        mask = context.inputs.get("attention_mask")
        pixels = model.pixel_groups(context.inputs.get("pixel_values"), len(ids))
        ids, mask = model.expand_crops(ids, mask, pixels)
        context.expanded_ids = ids
        cap = model.max_length
        context.inputs.update(input_ids=ids[:, -cap:], attention_mask=mask[:, -cap:])
        return ids[0, -cap:].tolist()

    def decode_step(self, input_ids, cache, context, values):
        if context.expanded_ids is None:
            return super().decode_step(input_ids, cache, context, values)
        ids = context.expanded_ids
        context.expanded_ids = None
        pixels = self.model.pixel_groups(values.get("pixel_values"), len(ids))
        features = self.model.embed_media(ids, pixels)[:, -self.model.max_length:]
        mask = context.attention_mask
        return self.model._text_forward(
            inputs_embeds=features, position_ids=self.position_ids(mask, input_ids.size(1)),
            attention_mask=mask, cache=cache, use_cache=True,
        ).logits[:, -1]


class StandaloneLegacyOvis(_ImageTokenDecoder):
    """CLIP, SigLIP, and AIMv2 Ovis checkpoints with text and prepared media."""

    prefill_class = _LegacyOvisPrefill

    def normalize_checkpoint_index(self, index):
        """Accept canonical vision-MLP names from a GPTQModel dense checkpoint.

        Released Ovis 1.x backbones spell the vision MLP ``fc1``/``fc2`` (and
        ``fc1``/``fc3``/``fc2`` for the gated AIMv2 tower). Dense checkpoints
        written by the vendored ports use the canonical ``up``/``down`` (and
        ``gate``) names, so map them back while leaving the text decoder alone.
        """
        mapping = self._vision_mlp_names

        def vision_key(name):
            if name.startswith(_COMMUNITY_VISION_PREFIX):
                # The Ovis2 AIMv2 tower names its block attention ``attention``.
                return name.replace(".self_attn.", ".attention.")
            if name.startswith(_LEGACY_VISION_PREFIX):
                # The released SigLIP head names its attention ``attention``; the
                # vendored port registers the canonical ``self_attn`` container.
                name = name.replace(".head.self_attn.", ".head.attention.")
                for canonical, released in mapping:
                    if canonical in name:
                        return name.replace(canonical, released)
            return name

        return rename_checkpoint_keys(index, vision_key, "Ovis vision")

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.community = config["model_type"] == "ovis2"
        architecture = "Ovis2ForConditionalGeneration" if self.community else "Ovis"
        if config.get("architectures") not in (None, [], [architecture]):
            raise ValueError("Unsupported Ovis architecture")
        if self.community:
            options = config.get("vision_config") or {}
            vision = _AIM_DEFAULTS | options | {"model_type": "aimv2"}
            text = dict(config.get("text_config") or {})
            version = "2"
            self._vision_mlp_names = ()
        else:
            options = config["visual_tokenizer_config"]
            kind = options.get("model_type")
            vision = dict(options["backbone_config"])
            if kind == "aimv2_visual_tokenizer" and vision.get("model_type") == "aimv2":
                version, vision = "2", _AIM_DEFAULTS | vision
                self._vision_mlp_names = ((".mlp.gate.", ".mlp.fc1."), (".mlp.up.", ".mlp.fc3."),
                                          (".mlp.down.", ".mlp.fc2."))
            elif kind == "clip_visual_tokenizer" and vision.get("model_type") == "clip_vision_model":
                version, vision = ("1.5" if "hd_booster" in options else "1.0"), clip_vision_config(vision)
                self._vision_mlp_names = ((".mlp.up.", ".mlp.fc1."), (".mlp.down.", ".mlp.fc2."))
            elif kind == "siglip_visual_tokenizer" and vision.get("model_type") == "siglip_vision_model":
                version, vision = ("1.5" if "hd_booster" in options else "1.6"), _SIGLIP_DEFAULTS | vision
                self._vision_mlp_names = ((".mlp.up.", ".mlp.fc1."), (".mlp.down.", ".mlp.fc2."))
            else:
                raise ValueError("Unsupported Ovis visual tokenizer or backbone")
            version = config.get("ovis_version") or version
            depths = options.get("depths")
            if isinstance(depths, str):
                depths = [int(value) for value in depths.split("|")]
            if depths:
                if len(depths) != 1:
                    raise ValueError("Ovis visual depths require one encoder depth")
                vision["layers_hidden"] = _positive_int(depths[0], "Ovis vision depth")
            text = dict(config["llm_config"])
        text_type = text.get("model_type", "qwen2" if version == "2" else "llama")
        if version not in ("1.0", "1.5", "1.6", "2") or text_type not in _DECODERS or (version == "2" and text_type != "qwen2"):
            raise ValueError("Unsupported Ovis text backbone or release version")
        kind = vision["model_type"]
        if (
            (version == "2") != (kind == "aimv2")
            or version == "1.0" and kind != "clip_vision_model"
            or version == "1.6" and (kind != "siglip_vision_model" or options.get("hd_booster") is not None)
        ):
            raise ValueError("Ovis release version requires its matching vision backbone")
        if config.get("hidden_size") not in (None, text["hidden_size"]):
            raise ValueError("Ovis visual and text embedding widths must match")
        self.tied_weights = bool(
            config.get("tie_word_embeddings", text.get("tie_word_embeddings", text_type == "gemma2"))
            and not config.get("disable_tie_weight", False)
        )
        text.update(model_type=text_type, tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))
        decoder_class = _DECODERS[text_type]
        self.gemma_gain = text["hidden_size"]**0.5 if text_type == "gemma2" else 1
        self.max_length = _positive_int(config.get("multimodal_max_length", 32768), "Ovis multimodal_max_length")
        visual = _OvisVisualVocabulary(options, vision, version, self.community)
        vocab = nn.Embedding(visual.vocab_size, text["hidden_size"])
        if self.community:
            self.model = nn.Module()
            self.model.vision_tower = visual
            self.model.visual_embeddings_table = vocab
            self._attach_decoder(text, decoder_class)
            self.atom = config.get("image_token_id", 151665)
            self.indicators = tuple(config.get("visual_indicator_token_ids", range(151666, 151671)))
            if len(self.indicators) != visual.indicators:
                raise ValueError("Ovis visual indicator configuration must match the visual vocabulary")
        else:
            self.llm = decoder_class(text)
            self.checkpoint_attention_aliases = getattr(self.llm, "checkpoint_attention_aliases", None)
            self._text_forward = self.llm.forward
            self._text_dispatch = self.llm.continuous_dispatch
            self.visual_tokenizer = visual
            self.vte = vocab
            # Tied-key bookkeeping runs on canonical checkpoint names (the raw
            # released ``embed_tokens`` alias is canonicalized before use).
            self.tied_embedding_key, self.tied_head_key = (
                "llm.model.token_embedding.weight",
                "llm.lm_head.weight",
            )
            self.atom = OVIS_IMAGE_ATOM_ID if visual.partitioned else OVIS_IMAGE_TOKEN_ID
            self.indicators = tuple(OVIS_IMAGE_INDICATOR_IDS) if visual.partitioned else ()
        self.eval()

    @classmethod
    def from_dense_index(cls, config, index):
        text = config.get("llm_config") or {}
        if config["model_type"] == "ovis" and text.get("model_type") == "gemma2" and text.get("tie_word_embeddings"):
            tables = [index.refs.get(key) for key in _LEGACY_TABLES]
            if all(ref is not None and ref.shape == (256000, 3584) and ref.dtype == torch.bfloat16 for ref in tables):
                weight_map = {key: Path(ref.path).name for key, ref in index.refs.items()}
                if _weight_map_digest(weight_map) == _GEMMA15_RELEASE_SHARD_MAP:
                    # This Ovis1.5 archive stores distinct tensors despite its nested tie flag.
                    config = {**config, "tie_word_embeddings": False, "disable_tie_weight": True,
                              "llm_config": {**text, "tie_word_embeddings": False}}
                    model = cls(config)
                    model.packed_config = config
                    return model
        return cls(config)

    def get_input_embeddings(self):
        return self.calibration_decoder.token_embedding

    @staticmethod
    def pixel_groups(values, batch):
        if values is None:
            return (None,) * batch
        if isinstance(values, torch.Tensor):
            values = [values] if values.ndim == 4 else list(values.unbind(0)) if values.ndim == 5 else ()
        if len(values) != batch or any(value is not None and (not isinstance(value, torch.Tensor) or value.ndim != 4)
                                      for value in values):
            raise ValueError("Ovis requires one pixel_values crop group per text row")
        return values

    def expand_crops(self, ids, mask, pixels):
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Ovis input_ids must be a nonempty token matrix")
        mask = torch.ones_like(ids) if mask is None else torch.as_tensor(mask, device=ids.device)
        if mask.shape != ids.shape:
            raise ValueError("Ovis attention_mask must match input_ids before crop expansion")
        marks = ids == self.atom
        counts = [0 if group is None else len(group) for group in pixels]
        if marks.sum(-1).tolist() != counts or bool((marks & ~mask.bool()).any()):
            raise ValueError("Ovis image atoms and visual crops must match")
        if not any(counts):
            return ids, mask
        repeat = torch.where(marks, self.visual_tokenizer.patches_per_crop, 1)
        filled = mask.masked_fill(marks, 1)
        # Each prepared crop expands one logical token into a fixed patch block.
        return tuple(
            nn.utils.rnn.pad_sequence([row.repeat_interleave(n) for row, n in zip(data, repeat, strict=True)], batch_first=True)
            for data in (ids, filled)
        )

    def embed_media(self, ids, pixels):
        visual, vocab = (self.model.vision_tower, self.model.visual_embeddings_table) if self.community else (
            self.visual_tokenizer, self.vte
        )
        negative = ids < 0
        if not self.community and not torch.isin(ids[negative], ids.new_tensor((self.atom, *self.indicators))).all():
            raise ValueError("Unknown Ovis negative placeholder")
        weight = self.get_input_embeddings().weight
        embeddings = F.embedding(ids.masked_fill(negative, 0), weight)
        crops = [group.to(device=vocab.weight.device) for group in pixels if group is not None and len(group)]
        marks = ids == self.atom
        if crops:
            features = visual(torch.cat(crops)) @ vocab.weight
            self.validate_media_groups(marks, [features.size(1)] * features.size(0), "Ovis crops must match each prompt row")
            embeddings = self.merge_features(embeddings, marks, features)
        elif marks.any():
            raise ValueError("Ovis image positions require prepared crops")
        if self.indicators:
            for marker, value in zip(self.indicators, vocab.weight[-len(self.indicators):], strict=True):
                embeddings = torch.where((ids == marker).unsqueeze(-1), value, embeddings)
        return embeddings if self.gemma_gain == 1 else embeddings * embeddings.new_tensor(self.gemma_gain)

    def media_embeddings(self, input_ids, pixel_values):
        if pixel_values is None:
            return None
        if not torch.is_tensor(pixel_values) or pixel_values.ndim != 4:
            raise ValueError("Ovis community pixel_values must have shape [crops, channels, height, width]")
        return self.embed_media(input_ids, (pixel_values,))

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, pixel_values=None):
        if self.community:
            return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, pixel_values=pixel_values)
        if cache is not None and cache.get_seq_length():
            return self._text_forward(input_ids, position_ids, attention_mask, cache, use_cache)
        if pixel_values is None and not (input_ids < 0).any() and input_ids.size(1) <= self.max_length:
            return self._text_forward(input_ids, position_ids, attention_mask, cache, use_cache)
        groups = self.pixel_groups(pixel_values, input_ids.size(0))
        ids, mask = self.expand_crops(input_ids, attention_mask, groups)
        embeds = self.embed_media(ids, groups)[:, :self.max_length]
        return self._text_forward(
            inputs_embeds=embeds, position_ids=position_ids, attention_mask=mask[:, :self.max_length],
            cache=cache, use_cache=use_cache,
        )
