# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Inkling 2 image-conditioned generation using prepared pixel blocks."""

from types import SimpleNamespace

import torch
from torch import nn

from .activations import ACT2FN
from .inkling2_text import StandaloneInkling2LoopText, StandaloneInkling2Text
from .inkling2_vision import Inkling2VisionCore
from .llava import _ImageTokenDecoder, _ModalPrefill
from .model_config import _positive_float, _positive_int


def _vision_settings(source, text_width):
    config = {
        "hidden_size": 1024, "layers_hidden": 23, "attention_heads": 16,
        "channels": 3, "posemb_grid_size": 32, "hidden_act": "gelu",
        "layer_norm_eps": 1e-5, "attention_dropout": 0.0, "mlp_ratio": 4.0,
        "layer_scale_init_value": 0.1, "projection_hidden_dim": 4096,
        "projector_bias": False, "rope_theta": 10000.0, "text_hidden_size": text_width,
        **source,
    }
    config["patch_size"] = source.get("patch_size", source.get("native_patch_size", 20))
    config["spatial_merge_size"] = source.get("spatial_merge_size", source.get("adapter_merge_size", 2))
    width = _positive_int(config["hidden_size"], "vision.hidden_size")
    heads = _positive_int(config["attention_heads"], "vision.attention_heads")
    if width % (4 * heads) or config["text_hidden_size"] != text_width:
        raise ValueError("Inkling 2 requires complete rotary pairs on both image axes and the text projection width")
    config["head_dim"] = width // heads
    if config.get("intermediate_size") is None:
        config["intermediate_size"] = int(width * _positive_float(config["mlp_ratio"], "vision.mlp_ratio"))
    for name in (
        "channels", "patch_size", "spatial_merge_size", "posemb_grid_size", "layers_hidden",
        "intermediate_size", "projection_hidden_dim",
    ):
        _positive_int(config[name], "vision." + name)
    for name in ("layer_norm_eps", "rope_theta"):
        _positive_float(config[name], "vision." + name)
    if config["hidden_act"] not in ACT2FN or type(config["projector_bias"]) is not bool:
        raise ValueError("Invalid Inkling 2 image activation or projector bias")
    return SimpleNamespace(**config)


class _Inkling2MediaPrefill(_ModalPrefill):
    def position_ids(self, mask, length):
        return torch.arange(mask.size(-1) - length, mask.size(-1), device=mask.device)[None]


class StandaloneInkling2(_ImageTokenDecoder):
    family = "inkling2"
    text_class = StandaloneInkling2Text
    architecture = "Inkling2ForConditionalGeneration"
    vision_options = frozenset({"image_grid_thw"})
    prefill_class = _Inkling2MediaPrefill
    activation_dtype_key = "model.language_model.token_embedding.weight"

    def __init__(self, config, *, index=None):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], [self.architecture]):
            raise ValueError(f"Expected {self.architecture}")
        self.config = config.copy()
        text = dict(config.get("text_config") or {})
        family = self.text_class.family
        if text.get("model_type", family) != family:
            raise ValueError(f"{self.family} requires an {family} language backbone")
        text.update(model_type=family, quantization_config=config.get("quantization_config"))
        text.pop("architectures", None)
        self.model = nn.Module()
        builder = self.text_class if index is None else lambda payload: self.text_class.from_dense_index(payload, index)
        decoder = self._attach_decoder(text, builder)
        self.image_token_id = config.get("image_token_id", 200054)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < decoder.arch.vocabulary.embedding_rows:
            raise ValueError("Inkling 2 image_token_id must lie in the checkpoint vocabulary")
        self.model.vision_tower = Inkling2VisionCore(
            _vision_settings(config.get("vision_config") or {}, decoder.arch.hidden_size)
        )
        self.keep_in_fp32 = {
            name.replace("model.", "model.language_model.", 1) for name in decoder.keep_in_fp32
        }
        self.eval()

    @classmethod
    def from_dense_index(cls, config, index):
        return cls(config, index=index)

    from_packed_index = from_dense_index

    def initialize_runtime_buffers(self, device):
        rotary = self.model.vision_tower.rotary
        rotary.inv_freq = rotary._compute_inv_freq(device)

    @staticmethod
    def checkpoint_export_key(name):
        return name.replace(".attn_input.", ".attention_input.")

    def normalize_checkpoint_index(self, index):
        return self.calibration_decoder.normalize_text_index(index, layers="model.language_model.layers")

    def get_image_features(self, pixel_values, image_grid_thw=None):
        tower = self.model.vision_tower
        settings = tower.config
        edge = settings.spatial_merge_size * settings.patch_size
        if (
            not isinstance(image_grid_thw, torch.Tensor) or image_grid_thw.ndim != 2
            or image_grid_thw.size(-1) != 3 or not image_grid_thw.size(0)
            or image_grid_thw.dtype not in (torch.int32, torch.int64)
            or bool((image_grid_thw[:, 0] != 1).any()) or bool((image_grid_thw[:, 1:] <= 0).any())
        ):
            raise ValueError("Inkling 2 requires positive image grids shaped [images, 3] with one time step")
        if (
            not isinstance(pixel_values, torch.Tensor) or not pixel_values.is_floating_point()
            or pixel_values.ndim != 4 or pixel_values.shape[1:] != (edge, edge, settings.channels)
            or pixel_values.size(0) != int(image_grid_thw[:, 1:].prod(-1).sum())
        ):
            raise ValueError("Inkling 2 pixel blocks must match the channels-last encoder geometry and image grids")
        return tower(pixel_values.to(self.device), image_grid_thw.cpu())[1]

    def media_embeddings(self, input_ids, pixel_values, image_grid_thw=None):
        if pixel_values is None:
            if image_grid_thw is not None:
                raise ValueError("Inkling 2 image grids require pixel values")
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features = self.get_image_features(pixel_values, image_grid_thw)
        slots = input_ids == self.image_token_id
        self.validate_media_groups(
            slots, image_grid_thw[:, 1:].prod(-1).tolist(), "Inkling 2 image blocks must correspond to one prompt",
        )
        return self.merge_features(self.get_input_embeddings()(input_ids), slots, features)


class StandaloneInkling2Loop(StandaloneInkling2):
    family = "inkling2_loop"
    text_class = StandaloneInkling2LoopText
    architecture = "Inkling2LoopForConditionalGeneration"
