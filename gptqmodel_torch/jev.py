# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native one-pass option scoring for JEV, GEV and D3 checkpoints."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .dimensions import StandaloneConfigBoundary
from .gemma4 import StandaloneGemma4Text
from .gemma4_composite import StandaloneGemma4
from .jev_metadata import JEV_ARCHITECTURE, QUESTION_TYPES, decision_settings
from .qwen3_vl import StandaloneQwen35VL
from .qwen_delta import GatedDeltaNet
from .qwen_hybrid import StandaloneQwenHybrid


@dataclass(frozen=True)
class DecisionOutput:
    """Flat option logits and calibrated probabilities in batch/question order."""

    logits: torch.Tensor
    probabilities: torch.Tensor


class _DecisionText(StandaloneQwenHybrid):
    has_language_head = False


class _DecisionVL(StandaloneQwen35VL):
    text_class = _DecisionText


class _DecisionGemmaText(StandaloneGemma4Text):
    has_language_head = False

    def project_logits(self, hidden):
        return hidden


class _DecisionGemma(StandaloneGemma4):
    decoder_class = _DecisionGemmaText


_DECISION_BACKBONES = {
    "qwen3_5_text": (_DecisionText, "Qwen3_5ForCausalLM"),
    "qwen3_5": (_DecisionVL, "Qwen3_5ForConditionalGeneration"),
    "gemma4": (_DecisionGemma, "Gemma4ForConditionalGeneration"),
}


class StandaloneJev(nn.Module, metaclass=StandaloneConfigBoundary):
    def __init__(self, config):
        super().__init__()
        if config.get("architectures") not in (None, [], [JEV_ARCHITECTURE]):
            raise ValueError(f"Expected {JEV_ARCHITECTURE}")
        backbone = config.get("text_config")
        family = backbone.get("model_type") if isinstance(backbone, dict) else None
        if not isinstance(family, str) or family not in _DECISION_BACKBONES:
            raise ValueError("Native JEV requires a Qwen3.5 or Gemma 4 backbone")
        multimodal = family != "qwen3_5_text"
        text = backbone.get("text_config") if multimodal else backbone
        width = text.get("hidden_size") if isinstance(text, dict) else None
        settings = decision_settings(config.get("decision_settings"), hidden_size=width)
        causal = settings["attention_mode"] == "causal"
        if family == "gemma4" and not causal:
            raise ValueError("Native Gemma 4 decision checkpoints require causal text attention")
        decoder, architecture = _DECISION_BACKBONES[family]
        self.backbone = decoder({
            **backbone, "quantization_config": config.get("quantization_config"),
            "tie_word_embeddings": False, "architectures": [architecture],
        })
        if family != "gemma4":
            self.calibration_decoder.causal_full_attention = causal
        path = "model.language_model" if multimodal else "model"
        self.activation_dtype_key = self.calibration_embedding_key = f"backbone.{path}.token_embedding.weight"
        self.keep_in_fp32 = (
            "proj.weight", "proj.bias", "A_log",
            *(f"{name}.norm.weight" for name, module in self.named_modules() if isinstance(module, GatedDeltaNet)),
        )
        self.config = config
        self.packed_config = {key: value for key, value in config.items() if key != "decision_source"}
        self.proj = nn.Linear(width, len(settings["labels"]), bias=settings["bias"], dtype=torch.float32)
        self.option_labels = {kind: tuple(settings["labels"][slice(*settings["ranges"][kind])]) for kind in QUESTION_TYPES}
        self.option_ranges = tuple(settings["ranges"][kind] for kind in QUESTION_TYPES)
        self.temperatures = tuple(settings["temperatures"][kind] for kind in QUESTION_TYPES)
        self.softcap = settings.get("softcap")
        self.eval()

    def source_checkpoint_index(self, source, index):
        source_layout = self.config.get("decision_source")
        if source_layout is None:
            return index
        from .jev_checkpoint import prepare_decision_source

        refs, head = prepare_decision_source(source, index.refs, source_layout)
        index = self.backbone.normalize_checkpoint_index(CheckpointIndexView(refs))
        return CheckpointIndexView({**{"backbone." + name: ref for name, ref in index.refs.items()}, **head})

    @property
    def calibration_decoder(self):
        return getattr(self.backbone, "calibration_decoder", self.backbone)

    @property
    def processor_options(self):
        return self.backbone.processor_options

    def calibration_media(self, ids, **media):
        return self.backbone.calibration_media(ids, **media)

    def initialize_runtime_buffers(self, device):
        initialize = getattr(self.backbone, "initialize_runtime_buffers", None)
        if initialize is not None:
            initialize(device)

    def allows_nonfinite_dense(self, name, value):
        validate = getattr(self.backbone, "allows_nonfinite_dense", None)
        return validate is not None and name.startswith("backbone.") and validate(name.removeprefix("backbone."), value)

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def forward(self, input_ids, marks, num_options, question_type_ids, *, attention_mask=None, **prepared):
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("JEV input_ids must be a nonempty [batch, sequence] tensor")
        if (
            any(arg.dtype not in (torch.int32, torch.int64) for arg in (marks, num_options, question_type_ids))
            or any(arg.shape != marks.shape for arg in (num_options, question_type_ids))
            or not marks.numel() or marks.numel() % input_ids.size(0)
        ):
            raise ValueError("JEV needs matching integer marks, option counts and question types for each batch row")
        if prepared.keys() & {"use_cache", "cache", "inputs_embeds"}:
            raise ValueError("JEV scoring requires complete input sequences")
        marks = marks.to(input_ids.device, torch.int64).reshape(input_ids.size(0), -1) - 1
        counts = num_options.to(input_ids.device, torch.int64).flatten()
        kinds = question_type_ids.to(input_ids.device, torch.int64).flatten()
        if torch.any((marks < 0) | (marks >= input_ids.size(1))) or torch.any((kinds < 0) | (kinds >= len(QUESTION_TYPES))):
            raise ValueError("JEV marks or question types are out of range")
        rows = torch.arange(input_ids.size(0), device=input_ids.device)[:, None]
        if attention_mask is not None and (attention_mask.shape != input_ids.shape or not attention_mask[rows, marks].all()):
            raise ValueError("JEV marks must select unpadded tokens")
        starts, stops = kinds.new_tensor(self.option_ranges)[kinds].unbind(-1)
        if torch.any((counts < 1) | (counts > stops - starts)):
            raise ValueError("JEV option counts exceed the question type's slot range")
        hidden = self.backbone(input_ids, attention_mask=attention_mask, **prepared).logits
        logits = F.linear(hidden[rows, marks].float(), self.proj.weight, self.proj.bias).flatten(0, 1)
        if self.softcap is not None:
            logits = self.softcap * (logits / self.softcap).tanh()
        columns = torch.arange(logits.size(-1), device=logits.device)
        selected = (columns >= starts[:, None]) & (columns < (starts + counts)[:, None])
        temperature = logits.new_tensor(self.temperatures)[kinds, None]
        calibrated = (logits / temperature).masked_fill(~selected, -torch.inf).softmax(-1)
        return DecisionOutput(logits[selected], calibrated[selected])
