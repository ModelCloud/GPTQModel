# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OpenVLA-7B action generation from processor-normalized image tensors."""

import torch
from torch import nn

from .checkpoint_metadata import checkpoint_config
from .dimensions import StandaloneConfigBoundary
from .llama import _LlamaBackbone
from .llava import _ExpandedPromptPrefill, _VisionAttention, _VisionMLP
from .model_config import _positive_float, _positive_int
from .openvla_ops import (
    PrismaticProjector,
    action_bin_centers,
    action_bounds,
    action_prompt,
    action_stats,
    cached_visual_mask,
    expand_visual_prompt,
    unnormalize_action,
)


_TOWERS = (
    ("vit_large_patch14_reg4_dinov2.lvd142m", 1024, 24, 4096),
    ("vit_so400m_patch14_siglip_224", 1152, 27, 4304),
)


class _PrismaticAttention(_VisionAttention):
    output_projection_name = "proj"


class _ResidualScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale_factor = nn.Parameter(torch.ones(width))

    def forward(self, values):
        return values * self.scale_factor


class _PatchBlock(nn.Module):
    def __init__(self, config, scale):
        super().__init__()
        width = config["hidden_size"]
        self.input_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = _PrismaticAttention(config, fused_qkv=True)
        self.mlp = _VisionMLP(config)
        self.ls1 = _ResidualScale(width) if scale else nn.Identity()
        self.ls2 = _ResidualScale(width) if scale else nn.Identity()

    def forward(self, tokens):
        tokens = tokens + self.ls1(self.self_attn(self.input_layernorm(tokens)))
        return tokens + self.ls2(self.mlp(self.post_attention_layernorm(tokens)))


class _PatchTower(nn.Module):
    def __init__(self, size, options, defaults, *, registers):
        super().__init__()
        width, depth, inner = defaults
        if not isinstance(options, dict) or options.keys() - {"embed_dim", "depth", "attention_heads", "mlp_ratio"}:
            raise ValueError("OpenVLA vision overrides must describe its existing patch architecture")
        width = self.width = _positive_int(options.get("embed_dim", width), "vision embed_dim")
        depth = _positive_int(options.get("depth", depth), "vision depth")
        heads = _positive_int(options.get("attention_heads", 16), "vision num_heads")
        if depth < 2 or width % heads:
            raise ValueError("OpenVLA requires at least two vision blocks and evenly sized heads")
        if "mlp_ratio" in options:
            inner = int(_positive_float(options["mlp_ratio"], "vision mlp_ratio") * width)
            _positive_int(inner, "vision intermediate size")
        self.prefix = 5 if registers else 0
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, width, 14, stride=14)
        self.pos_embed = nn.Parameter(torch.empty(1, (size // 14) ** 2, width))
        if registers:
            self.cls_token = nn.Parameter(torch.empty(1, 1, width))
            self.reg_token = nn.Parameter(torch.empty(1, 4, width))
        config = {"hidden_size": width, "attention_heads": heads, "intermediate_size": inner, "hidden_act": "gelu"}
        self.blocks = nn.ModuleList(_PatchBlock(config, registers) for _ in range(depth))
        # The full tower remains checkpoint-owned. The projector consumes the penultimate block.
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, pixels):
        project = self.patch_embed.proj
        states = project(pixels.to(project.weight)).flatten(2).transpose(1, 2) + self.pos_embed
        if self.prefix:
            prefix = torch.cat((self.cls_token, self.reg_token), dim=1).expand(states.size(0), -1, -1)
            states = torch.cat((prefix, states), dim=1)
        for block in self.blocks[:-1]:
            states = block(states)
        return states[:, self.prefix:]


class _VisionBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (
            config.get("vision_backbone_id") != "dinosiglip-vit-so-224px"
            or config.get("use_fused_vision_backbone", True) is not True
            or config.get("timm_model_ids", [name for name, *_ in _TOWERS]) != [name for name, *_ in _TOWERS]
            or config.get("timm_override_act_layers", [None, None]) != [None, None]
        ):
            raise ValueError("Expected the OpenVLA-7B fused DINOv2 and SigLIP backbone")
        sizes = config.get("image_sizes", [224, 224])
        if (
            not isinstance(sizes, (tuple, list)) or len(sizes) != 2
            or any(type(size) is not int or size < 14 or size % 14 for size in sizes) or sizes[0] != sizes[1]
        ):
            raise ValueError("OpenVLA requires both vision towers on the same whole patch grid")
        specs = config.get("vision_backbone_kwargs", [{}, {}])
        if not isinstance(specs, (tuple, list)) or len(specs) != 2:
            raise ValueError("OpenVLA requires two vision tower specifications")
        self.size = sizes[0]
        self.featurizer = _PatchTower(self.size, specs[0], _TOWERS[0][1:], registers=True)
        self.fused_featurizer = _PatchTower(self.size, specs[1], _TOWERS[1][1:], registers=False)

    @property
    def width(self):
        return self.featurizer.width + self.fused_featurizer.width

    def forward(self, pixels):
        if (
            not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or not pixels.size(0)
            or pixels.shape[1:] != (6, self.size, self.size) or not pixels.is_floating_point()
        ):
            raise ValueError(f"OpenVLA expects processor pixels of shape [batch, 6, {self.size}, {self.size}]")
        first, second = pixels.split(3, dim=1)
        return torch.cat((self.featurizer(first), self.fused_featurizer(second)), dim=-1)


class _OpenVLAPrefill(_ExpandedPromptPrefill):
    def expand_inputs(self, input_ids, attention_mask, values):
        pixels = values.get("pixel_values")
        if pixels is None:
            return None, attention_mask
        embeds, mask, _ = self.model._media_prompt(self.model.get_input_embeddings()(input_ids), pixels, attention_mask)
        return embeds, mask


class StandaloneOpenVLA(nn.Module, metaclass=StandaloneConfigBoundary):
    family = "openvla"
    processor_options = frozenset({"pixel_values"})
    auxiliary_tensor_prefixes = ("vision_backbone.fused_featurizer.attn_pool.",)
    tied_embedding_key = "language_model.model.token_embedding.weight"
    tied_head_key = "language_model.lm_head.weight"

    def __init__(self, config):
        super().__init__()
        text = config.get("text_config")
        if (
            config.get("model_type") != self.family
            or config.get("architectures") not in (None, [], ["OpenVLAForActionPrediction"])
            or config.get("llm_backbone_id") != "llama2-7b-pure"
            or not isinstance(text, dict) or text.get("model_type") not in (None, "llama")
        ):
            raise ValueError("Expected an OpenVLA-7B checkpoint with the Llama-2 text decoder")
        self.config = dict(config)
        text = {
            "hidden_size": 4096, "intermediate_size": 11008, "layers_hidden": 32,
            "attention_heads": 32, "vocab": 32064, "max_position_embeddings": 2048, "rms_norm_eps": 1e-6,
            **text,
            "model_type": "llama", "quantization_config": config.get("quantization_config"),
        }
        self.language_model = _LlamaBackbone(text)
        self.tied_weights = text.get("tie_word_embeddings", False)
        self.vision_backbone = _VisionBackbone(config)
        self.projector = PrismaticProjector(True, self.vision_backbone.width, text["hidden_size"])
        self.action_bin_centers = action_bin_centers(config.get("n_action_bins", 256))
        self.token_count = text["vocab"]
        padding = _positive_int(config.get("pad_to_multiple_of", 64), "pad_to_multiple_of")
        self.action_vocab_size = _positive_int(self.token_count - padding, "action vocabulary size")
        self.action_eos_token_ids = self._eos_ids(text.get("eos_token_id", 2))
        self.eval()

    def _eos_ids(self, eos):
        if eos is None:
            return ()
        values = (eos,) if type(eos) is int else eos
        if not isinstance(values, (list, tuple)) or any(
            type(token) is not int or not 0 <= token < self.token_count for token in values
        ):
            raise ValueError("OpenVLA EOS token IDs must be within its vocabulary")
        return tuple(values)

    @staticmethod
    def checkpoint_export_key(key):
        if not key.startswith("vision_backbone."):
            return key
        return (
            key.replace(".self_attn.fused_qkv.", ".attn.qkv.")
            .replace(".self_attn.", ".attn.")
            .replace(".input_layernorm.", ".norm1.")
            .replace(".post_attention_layernorm.", ".norm2.")
        )

    def load_generation_settings(self, directory):
        settings = checkpoint_config(directory, "generation_config.json", optional=True) or {}
        if "eos_token_id" in settings:
            self.action_eos_token_ids = self._eos_ids(settings["eos_token_id"])

    @property
    def device(self):
        return self.language_model.device

    @property
    def dtype(self):
        return self.language_model.dtype

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_image_features(self, pixels):
        return self.projector(self.vision_backbone(pixels))

    def _media_prompt(self, embeddings, pixels, mask, positions=None):
        return expand_visual_prompt(embeddings, self.get_image_features(pixels), mask, positions)

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False,
        *, pixel_values=None, inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("OpenVLA requires exactly one of input_ids and inputs_embeds")
        patches = 0
        if cache is not None and cache.get_seq_length():
            if pixel_values is not None:
                raise ValueError("OpenVLA pixel values must be supplied during prefill")
            length = (input_ids if inputs_embeds is None else inputs_embeds).size(1)
            attention_mask = cached_visual_mask(attention_mask, cache, length)
        elif pixel_values is not None:
            embeddings = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
            inputs_embeds, attention_mask, position_ids = self._media_prompt(
                embeddings, pixel_values, attention_mask, position_ids,
            )
            patches = inputs_embeds.size(1) - embeddings.size(1)
            input_ids = None
        result = self.language_model(
            input_ids, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, inputs_embeds=inputs_embeds,
        )
        if patches and result.cache is not None:
            result.cache.prismatic_patch_count = patches
        return result

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        engine = self.language_model.continuous_dispatch(**kwargs)
        engine.conditional = _OpenVLAPrefill(self)
        return engine

    def get_action_stats(self, unnorm_key=None):
        return action_stats(self.config.get("norm_stats"), unnorm_key)

    def get_action_dim(self, unnorm_key=None):
        return len(self.get_action_stats(unnorm_key)["q01"])

    def prepare_action_prompt(self, input_ids, attention_mask=None):
        return action_prompt(input_ids, attention_mask, self.token_count)

    def decode_action_tokens(self, tokens, unnorm_key=None):
        bounds = action_bounds(self.get_action_stats(unnorm_key))
        return unnormalize_action(tokens, self.action_bin_centers, self.action_vocab_size, bounds)

    @torch.inference_mode()
    def predict_action_tokens(self, input_ids, *, pixel_values, attention_mask=None, unnorm_key=None):
        input_ids, attention_mask = self.prepare_action_prompt(input_ids, attention_mask)
        count = action_bounds(self.get_action_stats(unnorm_key))[0].numel()
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        embeddings, attention_mask, _ = self._media_prompt(
            self.get_input_embeddings()(input_ids), pixel_values, attention_mask,
        )
        positions = _OpenVLAPrefill.position_ids
        steps = self.language_model(
            inputs_embeds=embeddings, attention_mask=attention_mask,
            position_ids=positions(attention_mask, embeddings.size(1)), use_cache=True,
        )
        tokens = []
        for i in range(count):
            token = steps.logits[:, -1:].argmax(-1)
            tokens.append(token.flatten())
            if i + 1 == count:
                break
            if self.action_eos_token_ids and token.item() in self.action_eos_token_ids:
                raise ValueError("OpenVLA generation ended before producing a complete action")
            attention_mask = torch.cat((attention_mask, torch.ones_like(token)), dim=1)
            steps = self.language_model(
                token, attention_mask=attention_mask, position_ids=positions(attention_mask, 1),
                cache=steps.cache, use_cache=True,
            )
        return torch.cat(tokens)

    def predict_action(self, input_ids, *, pixel_values, attention_mask=None, unnorm_key=None):
        tokens = self.predict_action_tokens(
            input_ids, pixel_values=pixel_values, attention_mask=attention_mask, unnorm_key=unnorm_key,
        )
        return self.decode_action_tokens(tokens, unnorm_key)
