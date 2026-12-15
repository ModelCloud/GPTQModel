# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone LLaVA inference with a CLIP vision tower and packed Llama decoder."""

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_leaves, tree_map

from .activations import ACT2FN
from .attention import _AttentionProjections
from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .dimensions import StandaloneConfigBoundary
from .dispatch import ContinuousBatcher
from .llama import _LlamaBackbone
from .llava_config import llava_image_token_id, llava_vision_config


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
    if name == "relu2":
        return ACT2FN[name]
    raise ValueError(f"Unsupported LLaVA activation {name!r}")


class _VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.size = _pair(config["image_size"])
        self.patch = _pair(config["patch_size"])
        self.grid = tuple(size // step for size, step in zip(self.size, self.patch))
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.patch_embedding = nn.Conv2d(config["channels"], width, self.patch, stride=self.patch, bias=False)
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


class _VisionAttention(_AttentionProjections):
    def forward(self, tokens, attention_mask=None):
        batch, length, width = tokens.shape
        shape = (batch, length, self.heads, width // self.heads)
        q, k, v = (value.reshape(shape).transpose(1, 2) for value in self.project_qkv(tokens))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        return getattr(self, self.output_projection_name)(attended.transpose(1, 2).reshape_as(tokens))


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
    attention_class = _VisionAttention

    def __init__(self, config):
        super().__init__()
        self.self_attn = self.attention_class(config)
        self.input_layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.mlp = _VisionMLP(config)
        self.post_attention_layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, x, attention_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), attention_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class _ClipVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = _VisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_VisionLayer(config) for _ in range(config["layers_hidden"]))
        self.final_layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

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
    input_projection = "linear_1"
    output_projection = "linear_2"

    def __init__(self, in_features, width, bias, activation, *, out_features=None):
        super().__init__()
        self.add_module(self.input_projection, nn.Linear(in_features, width, bias=bias))
        self.add_module(self.output_projection, nn.Linear(width, width if out_features is None else out_features, bias=bias))
        self.activate = _activation(activation)

    def forward(self, x):
        return getattr(self, self.output_projection)(self.activate(getattr(self, self.input_projection)(x)))


@dataclass
class _ModalRequest:
    inputs: dict
    attention_mask: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None


class _ModalPrefill:
    context_class = _ModalRequest

    def __init__(self, model):
        self.model = model

    def new_context(self, values):
        inputs = dict(values or {})
        unknown = inputs.keys() - {"input_ids", "attention_mask"} - self.model.processor_options
        if unknown:
            raise ValueError(f"Unsupported processor inputs {sorted(unknown)}")
        device = self.model.device
        inputs = tree_map(lambda value: value.detach().to(device, copy=True) if torch.is_tensor(value) else value, inputs)
        ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
        return self.context_class(inputs, ready=ready)

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        if position == 0:
            if context.ready is not None:
                stream = torch.cuda.current_stream(input_ids.device)
                stream.wait_event(context.ready)
                for value in tree_leaves(context.inputs):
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
            values = self.continuation_inputs(context)
            context.attention_mask = torch.cat((context.attention_mask, torch.ones_like(input_ids)), dim=1)
        return self.decode_step(input_ids, cache, context, values)

    def decode_step(self, input_ids, cache, context, values):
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

    def continuation_inputs(self, context):
        return {}

    @staticmethod
    def position_ids(mask, length):
        return (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)[:, -length:]


@dataclass
class _ExpandedRequest(_ModalRequest):
    extra_tokens: int = 0


class _ExpandedPromptPrefill(_ModalPrefill):
    context_class = _ExpandedRequest

    def decode_step(self, input_ids, cache, context, values):
        embeds, context.attention_mask = self.expand_inputs(input_ids, context.attention_mask, values)
        length = input_ids.size(1) if embeds is None else embeds.size(1)
        if embeds is not None:
            context.extra_tokens = length - input_ids.size(1)
        if context.extra_tokens:
            cache = cache.for_expanded_prompt(context.extra_tokens, length)
        return self.model(
            input_ids if embeds is None else None,
            inputs_embeds=embeds,
            cache=cache,
            use_cache=True,
            attention_mask=context.attention_mask,
            position_ids=self.position_ids(context.attention_mask, length),
        ).logits[:, -1]


class _ImageTokenDecoder(nn.Module, metaclass=StandaloneConfigBoundary):
    text_backbone_name = "language_model"
    vision_options = frozenset()
    prefill_class = _ModalPrefill
    tied_embedding_key = "model.language_model.token_embedding.weight"
    tied_head_key = "lm_head.weight"

    @property
    def processor_options(self):
        return {"pixel_values"} | self.vision_options

    def _attach_decoder(self, text, decoder_class=_LlamaBackbone):
        decoder = decoder_class(text)
        # Expose the checkpoint hierarchy while using the existing text model's
        # prefill, decoding and page-mask routines on these very same modules.
        setattr(self.model, self.text_backbone_name, decoder.model)
        # Accept the checkpoint spelling the text family publishes for attention slots.
        self.checkpoint_attention_aliases = decoder.checkpoint_attention_aliases
        self.lm_head = decoder.lm_head
        self._text_forward = decoder.forward
        self._text_dispatch = decoder.continuous_dispatch
        self.eval()
        return decoder

    def get_input_embeddings(self):
        return getattr(self.model, self.text_backbone_name).token_embedding

    @property
    def calibration_decoder(self):
        return self._text_forward.__self__

    def initialize_runtime_buffers(self, device):
        """No per-device buffers by default."""

    def allows_nonfinite_dense(self, name, value):
        return False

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
        embeds = self.media_embeddings(input_ids, pixel_values, **vision_options)
        if embeds is None:
            return self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache
            )
        return self._text_forward(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )

    def media_embeddings(self, input_ids, pixel_values, **vision_options):
        if pixel_values is None:
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features = self.get_image_features(pixel_values, **vision_options)
        embeds = self.get_input_embeddings()(input_ids)
        return self.merge_features(embeds, input_ids == self.image_token_id, features)

    @staticmethod
    def validate_media_groups(slots, sizes, message):
        ends = [0, *accumulate(sizes)]
        rows = slots.sum(-1).cumsum(0).tolist()
        if not rows or rows[-1] != ends[-1] or not set(ends).issuperset(rows):
            raise ValueError(message)

    @staticmethod
    def merge_features(embeds, slots, features, *, modality="image"):
        if features.size(-1) != embeds.size(-1) or features.numel() != slots.sum().item() * embeds.size(-1):
            kind = "visual" if modality == "image" else modality
            raise ValueError(f"The number of {modality} placeholder tokens must match the projected {kind} features")
        return embeds.masked_scatter(slots.unsqueeze(-1), features.to(embeds))

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        dispatcher = self._text_dispatch(**kwargs)
        dispatcher.conditional = self.prefill_class(self)
        return dispatcher

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))


def _normalize_image_checkpoint_prefixes(index):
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
    return rename_checkpoint_prefixes(index, aliases, "image")


def _normalize_image_checkpoint_index(index):
    index = _normalize_image_checkpoint_prefixes(index)

    def vision_mlp(name):
        # Newer InternVL vision towers spell the patch-merger MLP ``up``/``down``;
        # the shared CLIP runtime keeps the released ``fc1``/``fc2`` names.
        if ".vision_tower." in name or "vision_model." in name:
            return name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
        return name

    return rename_checkpoint_keys(index, vision_mlp, "image")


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
            "vocab": 32000,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "attention_heads": 32,
            "layers_hidden": 32,
            **text_config,
        }
        self.tied_weights = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        vision = llava_vision_config(config)
        self.config = config.copy()
        self.image_token_id = llava_image_token_id(config)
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
