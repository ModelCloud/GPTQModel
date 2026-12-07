# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone LLaVA inference with a CLIP vision tower and packed Llama decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .dispatch import ContinuousBatcher
from .llama import StandaloneLlama


def _pair(value):
    pair = (value, value) if type(value) is int else value
    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(type(x) is not int or x < 1 for x in pair):
        raise ValueError("CLIP image and patch sizes must contain positive dimensions")
    return tuple(pair)


def _activation(name):
    if name == "quick_gelu":
        return lambda x: x * torch.sigmoid(1.702 * x)
    if name == "gelu":
        return F.gelu
    if name in ("gelu_new", "gelu_pytorch_tanh"):
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "silu":
        return F.silu
    if name == "relu":
        return F.relu
    raise ValueError(f"Unsupported LLaVA activation {name!r}")


class _VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.size = _pair(config["image_size"])
        self.patch = _pair(config["patch_size"])
        self.grid = tuple(size // step for size, step in zip(self.size, self.patch))
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.patch_embedding = nn.Conv2d(config["num_channels"], width, self.patch, stride=self.patch, bias=False)
        self.position_embedding = nn.Embedding(1 + self.grid[0] * self.grid[1], width)

    def forward(self, pixels, interpolate):
        if pixels.ndim != 4 or pixels.size(1) != self.patch_embedding.in_channels:
            raise ValueError("pixel_values must have shape [images, channels, height, width]")
        size = tuple(pixels.shape[-2:])
        if size != self.size and not interpolate:
            raise ValueError(f"CLIP vision tower expects images of size {self.size}")
        patches = self.patch_embedding(pixels.to(dtype=self.patch_embedding.weight.dtype))
        tokens = torch.cat(
            (self.class_embedding.expand(patches.size(0), 1, -1), patches.flatten(2).transpose(1, 2)), 1
        )
        pos = self.position_embedding.weight
        if size != self.size:
            grid = pos[1:].reshape(*self.grid, -1).permute(2, 0, 1)[None]
            grid = F.interpolate(grid, size=patches.shape[-2:], mode="bicubic", align_corners=False)
            pos = torch.cat((pos[:1], grid.flatten(2).transpose(1, 2)[0]))
        return tokens + pos


class _VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        if width % self.heads:
            raise ValueError("CLIP hidden_size must be divisible by num_attention_heads")
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.q_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, tokens, attention_mask=None):
        batch, length, width = tokens.shape
        shape = (batch, length, self.heads, width // self.heads)
        q, k, v = (proj(tokens).reshape(shape).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        return self.out_proj(attended.transpose(1, 2).reshape_as(tokens))


class _VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        intermediate = config["intermediate_size"]
        self.fc1 = nn.Linear(width, intermediate)
        self.fc2 = nn.Linear(intermediate, width)
        self.activation = _activation(config["hidden_act"])

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


class _VisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = _VisionAttention(config)
        self.layer_norm1 = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.mlp = _VisionMLP(config)
        self.layer_norm2 = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, x, attention_mask=None):
        x = x + self.self_attn(self.layer_norm1(x), attention_mask)
        return x + self.mlp(self.layer_norm2(x))


class _ClipVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = _VisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_VisionLayer(config) for _ in range(config["num_hidden_layers"]))
        self.post_layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, pixels, indices, interpolate):
        # State zero is the normalized embedding input to the first encoder block.
        depth = len(self.encoder.layers)
        if any(type(i) is not int or i < -depth - 1 or i > depth for i in indices):
            raise ValueError("vision_feature_layer indexes outside the CLIP encoder")
        indices = [i % (depth + 1) for i in indices]
        needed = set(indices)
        x = self.pre_layrnorm(self.embeddings(pixels, interpolate))
        features = {0: x} if 0 in needed else {}
        for i, layer in enumerate(self.encoder.layers[: max(needed)], 1):
            x = layer(x)
            if i in needed:
                features[i] = x
        return torch.cat([features[i] for i in indices], dim=-1)


class _Projector(nn.Module):
    def __init__(self, in_features, width, bias, activation):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, width, bias=bias)
        self.linear_2 = nn.Linear(width, width, bias=bias)
        self.activate = _activation(activation)

    def forward(self, x):
        return self.linear_2(self.activate(self.linear_1(x)))


@dataclass
class _ModalRequest:
    inputs: dict
    attention_mask: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None


class _ModalPrefill:
    def __init__(self, model):
        self.model = model

    def new_context(self, values):
        inputs = dict(values or {})
        unknown = inputs.keys() - {"input_ids", "attention_mask"} - self.model.processor_options
        if unknown:
            raise ValueError(f"Unsupported processor inputs {sorted(unknown)}")
        device = self.model.device
        for name, value in inputs.items():
            if torch.is_tensor(value):
                inputs[name] = value.detach().to(device, copy=True)
            elif isinstance(value, list):
                inputs[name] = tuple(value)
        ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
        return _ModalRequest(inputs, ready=ready)

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        if position == 0:
            if context.ready is not None:
                stream = torch.cuda.current_stream(input_ids.device)
                stream.wait_event(context.ready)
                for value in context.inputs.values():
                    if torch.is_tensor(value):
                        value.record_stream(stream)
                context.ready = None
            values = dict(context.inputs)
            supplied = values.pop("input_ids", None)
            if supplied is not None and not torch.equal(
                torch.as_tensor(supplied, device=input_ids.device).reshape(1, -1), input_ids
            ):
                raise ValueError("Processor input_ids differ from the submitted prompt")
            context.attention_mask = torch.as_tensor(
                values.pop("attention_mask", attention_mask), device=input_ids.device
            )
            if context.attention_mask.shape != input_ids.shape:
                raise ValueError("The processor attention_mask must match the prompt")
            context.inputs.clear()
        else:
            values = {}
            context.attention_mask = torch.cat((context.attention_mask, torch.ones_like(input_ids)), dim=1)
        mask = context.attention_mask
        positions = self.position_ids(mask, input_ids.size(1))
        return self.model(
            input_ids,
            attention_mask=mask,
            position_ids=positions,
            cache=cache,
            use_cache=True,
            **values,
        ).logits[:, -1]

    def position_ids(self, mask, length):
        return (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)[:, -length:]


class _ImageTokenDecoder(nn.Module):
    text_backbone_name = "language_model"
    vision_options = frozenset()
    tied_embedding_key = "model.language_model.embed_tokens.weight"
    tied_head_key = "lm_head.weight"

    @property
    def processor_options(self):
        return {"pixel_values"} | self.vision_options

    def _attach_decoder(self, text, decoder_class=StandaloneLlama):
        decoder = decoder_class(text)
        # Expose the checkpoint hierarchy while using the existing text model's
        # prefill, decoding and page-mask routines on these very same modules.
        setattr(self.model, self.text_backbone_name, decoder.model)
        self.lm_head = decoder.lm_head
        self._text_forward = decoder.forward
        self._text_dispatch = decoder.continuous_dispatch
        self.eval()

    def get_input_embeddings(self):
        return getattr(self.model, self.text_backbone_name).embed_tokens

    @property
    def device(self):
        return self.get_input_embeddings().weight.device

    @property
    def dtype(self):
        return self.get_input_embeddings().weight.dtype

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        pixel_values=None,
        **vision_options,
    ):
        unsupported = vision_options.keys() - self.vision_options
        if unsupported:
            raise TypeError(f"Unsupported image arguments {sorted(unsupported)}")
        if pixel_values is None:
            return self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache
            )
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features = self.get_image_features(pixel_values, **vision_options)
        embeds = self.get_input_embeddings()(input_ids)
        mask = input_ids == self.image_token_id
        if mask.sum().item() != features.shape[0] * features.shape[1]:
            raise ValueError("The number of image placeholder tokens must match the projected visual features")
        embeds = embeds.masked_scatter(mask.unsqueeze(-1), features.to(embeds))
        return self._text_forward(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        dispatcher = self._text_dispatch(**kwargs)
        dispatcher.conditional = _ModalPrefill(self)
        return dispatcher

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))


def _normalize_image_checkpoint_index(index):
    # Older HF checkpoints put the head inside language_model and some
    # CLIP versions wrapped the embedding/encoder modules in vision_model.
    aliases = (
        ("language_model.lm_head.", "lm_head."),
        ("language_model.model.", "model.language_model."),
        ("vision_tower.vision_model.", "model.vision_tower."),
        ("model.vision_tower.vision_model.", "model.vision_tower."),
        ("vision_tower.", "model.vision_tower."),
        ("multi_modal_projector.", "model.multi_modal_projector."),
    )
    refs = {}
    for key, ref in index.refs.items():
        target = key
        for old, new in aliases:
            if key.startswith(old):
                target = new + key[len(old) :]
                break
        if target in refs:
            raise ValueError(f"Conflicting image checkpoint keys for {target}")
        refs[target] = ref
    return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index


class StandaloneLlava(_ImageTokenDecoder):
    """LLaVA CLIP/Llama decoder accepting normalized pixels and expanded image tokens."""

    vision_options = frozenset({"interpolate_pos_encoding", "vision_feature_layer", "vision_feature_select_strategy"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "llava" or config.get("architectures") not in (
            None,
            [],
            ["LlavaForConditionalGeneration"],
        ):
            raise ValueError("Expected a Hugging Face LlavaForConditionalGeneration checkpoint")
        if "mm_vision_tower" in config or "mm_projector_type" in config:
            raise ValueError("Original LLaVA checkpoint layout requires conversion to the HF composite format")
        text_config = config.get("text_config") or {}
        if text_config.get("model_type", "llama") != "llama":
            raise ValueError("Standalone LLaVA requires a Llama text decoder")
        text = {
            "model_type": "llama",
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            **text_config,
        }
        self.tied_weights = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        vision = config.get("vision_config")
        if vision is None:
            vision = {
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "patch_size": 14,
                "image_size": 336,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
            }
        if vision.get("model_type", "clip_vision_model") != "clip_vision_model":
            raise ValueError("Standalone LLaVA requires a CLIP vision tower")
        vision = {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "num_channels": 3,
            "image_size": 224,
            "patch_size": 32,
            "hidden_act": "quick_gelu",
            "layer_norm_eps": 1e-5,
            **vision,
        }
        self.config = config.copy()
        self.image_token_id = config.get("image_token_id", config.get("image_token_index", 32000))
        self.feature_layers = config.get("vision_feature_layer", -2)
        self.strategy = config.get("vision_feature_select_strategy", "default")
        indices = self._indices(self.feature_layers)
        self.model = nn.Module()
        self.model.vision_tower = _ClipVision(vision)
        self.model.multi_modal_projector = _Projector(
            len(indices) * vision["hidden_size"],
            text["hidden_size"],
            config.get("multimodal_projector_bias", True),
            config.get("projector_hidden_act", "gelu"),
        )
        self._attach_decoder(text)

    @staticmethod
    def _indices(layers):
        indices = layers if isinstance(layers, (list, tuple)) else [layers]
        if not indices or any(type(i) is not int for i in indices):
            raise ValueError("vision_feature_layer must declare one or more encoder layer indices")
        return indices

    normalize_checkpoint_index = staticmethod(_normalize_image_checkpoint_index)

    def get_image_features(
        self,
        pixel_values,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        interpolate_pos_encoding=False,
    ):
        indices = self._indices(self.feature_layers if vision_feature_layer is None else vision_feature_layer)
        if len(indices) != len(self._indices(self.feature_layers)):
            raise ValueError("Selected CLIP layer count must match the projector input width")
        features = self.model.vision_tower(pixel_values, indices, interpolate_pos_encoding)
        strategy = vision_feature_select_strategy or self.strategy
        if strategy == "default":
            features = features[:, 1:]
        elif strategy != "full":
            raise ValueError("vision_feature_select_strategy must be 'default' or 'full'")
        return self.model.multi_modal_projector(features)
