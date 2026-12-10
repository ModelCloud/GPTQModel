# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Flash with BF16 compute and mixed MX/GPTQ projections."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from ..dimensions import StandaloneConfigBoundary
from ..dispatch import DEFAULT_PREFIX_STATE_BYTES, ContinuousBatcher, ContinuousDispatch
from ..gptq import GPTQLinear
from ..outputs import DecoderOutput
from .backbone import V41Backbone
from .layers import V41PackedLinear, fp8_roundtrip


@dataclass
class V41DecoderOutput(DecoderOutput):
    mtp_features: torch.Tensor | None = None

    def __iter__(self):
        yield from super().__iter__()
        if self.mtp_features is not None:
            yield "mtp_features"

    def __len__(self):
        return super().__len__() + int(self.mtp_features is not None)

    def __getitem__(self, key):
        if key == "mtp_features" and self.mtp_features is not None:
            return self.mtp_features
        return super().__getitem__(key)

    def to_tuple(self):
        return super().to_tuple() + (() if self.mtp_features is None else (self.mtp_features,))


def check_source(config):
    if not isinstance(config, dict) or (
        config.get("quant_method"),
        config.get("scale_fmt"),
        config.get("expert_dtype"),
        config.get("activation_scheme"),
        config.get("weight_block_size"),
    ) != ("fp8", "ue8m0", "fp4", "dynamic", [32, 32]):
        raise ValueError("DeepSeek V4.1 requires dynamic block-32 FP8/FP4 source weights")


class _PackedProjection(nn.Module):
    def __init__(self, source, spec):
        super().__init__()
        if (
            set(spec) != {"bits", "group_size", "sym", "desc_act", "pack_dtype"}
            or spec["bits"] != 4 or spec["pack_dtype"] != "int32"
            or type(spec["group_size"]) is not int or (spec["group_size"] < 1 and spec["group_size"] != -1)
            or not all(isinstance(spec[key], bool) for key in ("sym", "desc_act"))
        ):
            raise ValueError("DeepSeek V4.1 standalone supports INT4 GPTQ in int32 words")
        self.rounded_input = isinstance(source, V41PackedLinear)
        groups = getattr(source, "groups", 1)
        self.projections = nn.ModuleList(
            GPTQLinear(
                source.in_features,
                source.out_features // groups,
                spec["group_size"],
                getattr(source, "bias", None) is not None,
                checkpoint_format="gptq_v2",
            )
            for _ in range(groups)
        )

        for projection in self.projections:
            projection.scales = projection.scales.to(dtype=torch.float16)
            projection.register_buffer("qzeros_format", torch.tensor(2, dtype=torch.int64))

    def forward(self, x):
        values = fp8_roundtrip(x) if self.rounded_input else x.bfloat16()
        if len(self.projections) == 1:
            return self.projections[0](values).to(x.dtype)
        return torch.stack(
            [proj(value) for proj, value in zip(self.projections, values.unbind(-2), strict=True)], dim=-2
        ).to(x.dtype)


class StandaloneDeepseekV41(V41Backbone, nn.Module, metaclass=StandaloneConfigBoundary):
    def __init__(self, config):
        super().__init__()
        text = {
            "max_position_embeddings": 1048576,
            "rope_theta": 10000.0,
            "rope_parameters": None,
            "use_cache": True,
            "candidate_source_layer_id": None,
            "candidate_topk_blocks": 0,
            "candidate_block_size": 1,
            "engram_layer_ids": (),
            "engram_num_embeddings": (),
            "num_nextn_predict_layers": 0,
            "dspark_target_layer_ids": (),
            **config["text_config"],
        }
        if text.get("candidate_source_layer_id") == -1:
            text["candidate_source_layer_id"] = None
        vision = config.get("vision_config")
        specs = config.get("gptqmodel_v41_projections") or {}
        check_source(config.get("gptqmodel_v41_source_quantization") if specs else config["quantization_config"])
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(**text),
            vision_config=SimpleNamespace(**{"rms_norm_eps": 1e-6, **vision}) if vision else None,
            dtype=torch.bfloat16,
            image_token_id=config.get("image_token_id"),
        )
        self.init_backbone(self.config)
        self.vocab_size = text["vocab"]
        if specs and (
            config["quantization_config"].get("quant_method") != "gptq"
            or config["quantization_config"].get("checkpoint_format", "gptq_v2") != "gptq_v2"
        ):
            raise ValueError("DeepSeek V4.1 packed checkpoints require GPTQ v2")
        for path, spec in specs.items():
            if not path.startswith(("layers.", "vision.", "aligner.")) or ".engram." in path:
                raise ValueError(f"Unsupported DeepSeek V4.1 quantized projection {path}")
            source = self.get_submodule(path)
            if not isinstance(source, (V41PackedLinear, nn.Linear)):
                raise ValueError(f"Invalid DeepSeek V4.1 projection {path}")
            self.set_submodule(path, _PackedProjection(source, spec))
        self.eval()

    @property
    def device(self):
        return self.embed.weight.device

    def is_calibrating(self):
        return False

    @staticmethod
    def backbone_output(logits, past_key_values, mtp_features):
        return V41DecoderOutput(logits, past_key_values, mtp_features)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=False,
        pixel_values=None,
        image_grid_thw=None,
        logits_to_keep=0,
        engram_input_ids=None,
        output_mtp_features=False,
    ):
        return self.forward_backbone(
            input_ids,
            attention_mask,
            cache,
            inputs_embeds,
            use_cache,
            pixel_values,
            image_grid_thw,
            logits_to_keep,
            engram_input_ids,
            output_mtp_features,
        )

    def continuous_dispatch(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
    ):
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.embed.weight.dtype,
            vocab_size=self.vocab_size,
            model_masks=True,
            layer_count=len(self.layers),
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            max_prefix_state_bytes=max_prefix_state_bytes,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
