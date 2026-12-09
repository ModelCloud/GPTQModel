# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Microsoft GIT image and video prefixes with a packed causal decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .bart import _SelfCache
from .bert import _Layer
from .checkpoint import rename_checkpoint_prefixes
from .dispatch import ContinuousDispatch
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size
from .llava import _ClipVision, _ModalPrefill, _ModalRequest
from .llava_config import clip_vision_config
from .outputs import DecoderOutput


class _GitCache(_SelfCache):
    media_length = 0
    padding = None


@dataclass
class _GitRequest(_ModalRequest):
    media_length: int = 0


class _GitPrefill(_ModalPrefill):
    context_class = _GitRequest


class StandaloneGit(_StandaloneDecoder):
    """Decode text against a bidirectional prefix of projected CLIP features."""

    family = "git"
    cache_class = _GitCache
    mixed_windows = False
    window = None
    token_embedding_name = "word_embeddings"
    lm_projection_name = "output"
    tied_embedding_key = "git.embeddings.word_embeddings.weight"
    tied_head_key = "output.weight"
    processor_options = frozenset({"pixel_values", "interpolate_pos_encoding"})
    auxiliary_tensor_keys = (
        "git.embeddings.position_ids",
        "git.image_encoder.vision_model.embeddings.position_ids",
    )
    auxiliary_files = ("vocab.txt",)

    def __init__(self, config):
        nn.Module.__init__(self)
        if (
            config.get("model_type") != "git"
            or config.get("architectures") not in (None, [], ["GitForCausalLM"])
            or config.get("position_embedding_type", "absolute") != "absolute"
            or config.get("add_cross_attention")
        ):
            raise ValueError("Expected an absolute-position GitForCausalLM checkpoint")
        vision_config = config.get("vision_config")
        if not isinstance(vision_config, dict) or vision_config.get("model_type", "git_vision_model") != "git_vision_model":
            raise ValueError("GIT requires a CLIP vision configuration")
        vision = clip_vision_config({"patch_size": 16, **vision_config})
        self.config = config = dict(config)
        for name in (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "max_position_embeddings",
        ):
            _positive_int(config.get(name), name)
        for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_channels"):
            _positive_int(vision[name], f"vision_config.{name}")
        _positive_float(vision["layer_norm_eps"], "vision_config.layer_norm_eps")
        eps = _positive_float(config.setdefault("layer_norm_eps", 1e-12), "layer_norm_eps")
        width = config["hidden_size"]
        if width % config["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        act = config.get("hidden_act", "gelu")
        if act not in ("gelu", "gelu_new", "gelu_pytorch_tanh", "relu", "silu", "quick_gelu"):
            raise ValueError(f"Unsupported GIT activation {act!r}")
        frame_count = config.get("num_image_with_embedding")
        if frame_count is not None:
            _positive_int(frame_count, "num_image_with_embedding")
        group = packed_group_size(config) if config.get("quantization_config") is not None else None
        self.layer_windows = (None,) * config["num_hidden_layers"]

        self.git = nn.Module()
        embeddings = self.git.embeddings = nn.Module()
        embeddings.word_embeddings = nn.Embedding(config["vocab_size"], width, padding_idx=config.get("pad_token_id", 0))
        embeddings.position_embeddings = nn.Embedding(config["max_position_embeddings"], width)
        embeddings.LayerNorm = nn.LayerNorm(width, eps=eps)
        self.git.encoder = nn.Module()
        self.git.encoder.layer = nn.ModuleList(
            _Layer(config, i, group, ACT2FN[act]) for i in range(config["num_hidden_layers"])
        )
        self.git.image_encoder = nn.Module()
        self.git.image_encoder.vision_model = _ClipVision(vision)
        vision_width = vision["hidden_size"]
        self.git.visual_projection = nn.Module()
        self.git.visual_projection.visual_projection = nn.Sequential(
            nn.Linear(vision_width, width), nn.LayerNorm(width),
        )
        self.git.img_temporal_embedding = nn.ParameterList(
            nn.Parameter(torch.zeros(1, 1, vision_width)) for _ in range(frame_count or 0)
        )
        self.output = nn.Linear(width, config["vocab_size"])
        self.tie_weights()
        self.eval()

    @property
    def text_backbone(self):
        return self.git.embeddings

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_prefixes(index, (("git.img_temperal_embedding.", "git.img_temporal_embedding."),), "GIT")

    def _encode_pixels(self, pixels, batch, interpolate):
        if pixels.ndim not in (4, 5) or pixels.size(0) not in (1, batch):
            raise ValueError("GIT expects a BCHW image or BTCHW video matching the text batch")
        temporal = self.git.img_temporal_embedding
        video = pixels.ndim == 5
        if video and not 0 < pixels.size(1) <= len(temporal):
            raise ValueError("The number of frames exceeds the GIT checkpoint's temporal embeddings")
        tower = self.git.image_encoder.vision_model
        frames = pixels.flatten(0, 1) if video else pixels
        hidden = tower.post_layernorm(tower(frames, [-1], interpolate))
        if video:
            hidden = hidden.unflatten(0, pixels.shape[:2])
            frame_positions = torch.stack(list(temporal)[:pixels.size(1)], dim=1)
            hidden = (hidden + frame_positions).flatten(1, 2)
        return self.git.visual_projection.visual_projection(hidden).expand(batch, -1, -1)

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, pixel_values=None, interpolate_pos_encoding=False, logits_to_keep=0,
    ):
        if self.training:
            raise ValueError("Standalone GIT supports inference only")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        if x.ndim != 3 or not x.size(0) or not x.size(1) or x.size(-1) != self.config["hidden_size"]:
            raise ValueError("Expected a nonempty batch of GIT text embeddings")
        if use_cache and cache is None:
            cache = self.cache_class(self.layer_windows)

        paged = getattr(cache, "is_paged_dispatch_cache", False)
        if cache is not None and not paged and not isinstance(cache, self.cache_class):
            raise ValueError("Expected a GIT cache from a previous forward")
        request = cache.requests[0].context if paged else cache
        past = cache.get_seq_length() if cache is not None else 0
        media_length = request.media_length if request is not None else 0
        # Dispatch counts submitted text tokens while an append cache stores the physical prefix.
        text_past = past if paged else past - media_length
        if position_ids is None:
            position_ids = (torch.arange(x.size(1), device=x.device) + text_past)[None]
        self.validate_position_ids(position_ids, x.size(0), x.size(1))
        embeddings = self.git.embeddings
        x = embeddings.LayerNorm(x + embeddings.position_embeddings(position_ids))

        if pixel_values is not None:
            if past or (paged and request is None):
                raise ValueError("GIT media can only be supplied at the start of a private sequence")
            visual = self._encode_pixels(pixel_values, x.size(0), interpolate_pos_encoding)
            media_length = visual.size(1)
            x = torch.cat((visual, x), dim=1)

        if paged and media_length:
            cache = cache.for_expanded_prompt(media_length, x.size(1))
        physical_past = cache.get_seq_length() if cache is not None else 0
        mask = attention_mask
        padding = None
        if mask is None or mask.ndim == 2:
            keys = torch.arange(physical_past + x.size(1), device=x.device)
            queries = keys[physical_past:]
            mask = (keys <= queries[:, None]) | (keys < media_length)
            if attention_mask is None and isinstance(cache, _GitCache) and cache.padding is not None:
                attention_mask = F.pad(cache.padding, (0, x.size(1)), value=True)
            if attention_mask is not None:
                if attention_mask.shape != (x.size(0), keys.numel() - media_length):
                    raise ValueError("GIT attention_mask must cover current and cached text tokens")
                padding = attention_mask.to(dtype=torch.bool, copy=isinstance(cache, _GitCache))
                mask = mask & F.pad(padding, (media_length, 0), value=True)[:, None, None, :]
        elif mask.ndim != 4:
            raise ValueError("GIT attention_mask must be a 2-D padding mask or 4-D attention mask")
        elif not paged:
            shape = (x.size(0), self.config["num_attention_heads"], x.size(1), physical_past + x.size(1))
            if (
                any(size not in (1, expected) for size, expected in zip(mask.shape, shape))
                or mask.device != x.device
                or mask.dtype not in (torch.bool, torch.float32, x.dtype)
            ):
                raise ValueError("GIT 4-D attention_mask must match the attention shape, device, and dtype")

        for layer in self.git.encoder.layer:
            x = layer(x, mask, None, None, cache, None)
        if request is not None:
            request.media_length = media_length
        if isinstance(cache, _GitCache):
            cache.padding = padding
        if paged:
            x = x[:, -1:]
        else:
            indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            x = x[:, indices]
        return DecoderOutput(self.project_logits(x), cache)

    def continuous_dispatch(self, **kwargs):
        return ContinuousDispatch(self, conditional=_GitPrefill(self), **self._dispatch_settings(**kwargs))
