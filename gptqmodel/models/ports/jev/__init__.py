# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ....utils.hub import cached_file
from ..configuration import ModelingConfig
from ..native.auto import NativeConfig, NativeModel, NativeModelBase, NativeProcessor
from ..runtime import (
    ConfigBase,
    DecisionConfig,
    DecisionMixin,
    ModelOutput,
    Question,
    SubConfigSpec,
    can_return_tuple,
)
from ..runtime.checkpoint_io import CheckpointSidecar
from .templates import bare_template, readout_template


_JUDGE_HEAD = CheckpointSidecar(
    "head.safetensors", (("proj.weight", "proj.weight"), ("proj.bias", "proj.bias"))
)
_READOUT_HEAD = CheckpointSidecar("readout.safetensors", (("weight", "proj.weight"),))


class JevConfig(ModelingConfig):
    model_type = "jev"
    sub_configs = {"text_config": SubConfigSpec(NativeConfig, model_type="qwen3_5_text")}
    extra_config_files = ("judge_config.json", "calibration.json", "decision_config.json")

    def __init__(self, text_config=None, hidden_size=4096, num_verbalizers=24, softcap=None,
                 offsets=None, initializer_range=0.02, judge_config=None, decision_config=None,
                 calibration=None, **kwargs):
        if isinstance(text_config, dict) or text_config is None:
            data = dict(text_config or {})
            kind = data.pop("model_type", "qwen3_5_text")
            text_config = NativeConfig.build(kind, **data)
        if judge_config:
            slots = judge_config["slots"]
            hidden_size = judge_config["hidden_size"]
            num_verbalizers = slots["num_slots"]
            offsets = {kind: span[0] for kind, span in slots["ranges"].items()}
            softcap = judge_config.get("softcap")
        if decision_config:
            num_verbalizers = len(decision_config["codes"])
            hidden_size = text_config.get_text_config().hidden_size
            offsets = dict.fromkeys(Question.questions_types, 0)
            if decision_config.get("attention_mode") == "noncausal_full_attention":
                text_config.get_text_config().is_causal = False
        self.text_config = text_config
        self.hidden_size = hidden_size
        self.num_verbalizers = num_verbalizers
        self.offsets = {"noul": 0, "score": 2, "choice": 8} if offsets is None else dict(offsets)
        self.softcap = softcap
        self.initializer_range = initializer_range
        super().__init__(**kwargs)

    @staticmethod
    def decision_config(head_configs, text_config):
        judge = head_configs.get("judge_config")
        if judge:
            slots = judge["slots"]
            return DecisionConfig(
                chat_template=bare_template(text_config.get("model_type")),
                labels={kind: slots["verbalizers"][start:end] for kind, (start, end) in slots["ranges"].items()},
                noul_options=slots["verbalizers"][slice(*slots["ranges"]["noul"])],
                temperature=head_configs.get("calibration", {}).get("per_kind", {}),
                adapter=judge.get("adapter_subfolder"),
            )
        readout = head_configs.get("decision_config")
        if readout and "codes" in readout:
            return DecisionConfig(labels=dict.fromkeys(Question.questions_types, readout["codes"]),
                                  chat_template=readout_template(readout.get("prompt")),
                                  temperature=dict.fromkeys(Question.questions_types, readout.get("temperature", 1.0)),
                                  noul_options=["false", "true"])
        return None

    @classmethod
    def load(cls, src, *, auth: str | None = None, **kwargs):
        from ..native.auto import _hub_options

        hub_options = _hub_options(auth, kwargs)
        data, _ = cls.get_config_dict(src, **hub_options)
        if data.get("model_type") != cls.model_type:
            from ....utils.loading import get_config_selection_kwargs

            config = legacy_config(src, data, get_config_selection_kwargs(hub_options))
            if config is None:
                raise ValueError("Expected a JEV config or decision-head metadata")
            return config
        return super().load(src, auth=auth, **kwargs)


@dataclass
class JevDecisionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


def _read_sidecar(path, name, selection):
    found = cached_file(path, name, _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False, **selection)
    return json.loads(Path(found).read_text(encoding="utf-8")) if found else None


def _legacy_settings(path, selection):
    judge = _read_sidecar(path, "judge_config.json", selection)
    if judge and "slots" in judge:
        return {"judge_config": judge, "calibration": _read_sidecar(path, "calibration.json", selection) or {}}
    codes = _read_sidecar(path, "decision_config.json", selection)
    if codes and "codes" in codes and "attention_mode" in codes:
        return {"decision_config": codes}
    return None


def legacy_config(path, payload, selection):
    settings = _legacy_settings(path, selection)
    if settings:
        return JevConfig(text_config=payload, **settings)
    return None


class JevForDecision(DecisionMixin, NativeModelBase):
    objective = Objective.DECISION
    config_class = JevConfig
    base_model_prefix = "model"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = NativeModel.build(config.text_config)
        self.proj = nn.Linear(config.hidden_size, config.verbalizers)
        self.post_init()

    @classmethod
    def build(cls, config, **kwargs):
        if not isinstance(config, JevConfig):
            config = JevConfig(text_config=config, hidden_size=config.get_text_config().hidden_size)
        return super().build(config, **kwargs)

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        # A combined checkpoint can also use the legacy D3 key.
        if "weight" in state_dict:
            state_dict = dict(state_dict)
            state_dict.setdefault("proj.weight", state_dict.pop("weight"))
        return state_dict

    @classmethod
    def checkpoint_config(cls, path, **kwargs):
        from ....utils.loading import get_config_selection_kwargs

        selection = get_config_selection_kwargs(kwargs)
        payload, _ = ConfigBase.get_config_dict(path, **selection)
        settings = _legacy_settings(path, selection) if payload.get("model_type") != "jev" else None
        if settings is None:
            return None, None
        return JevConfig(text_config=payload, **settings), JevConfig.decision_config(settings, payload)

    @classmethod
    def load(cls, src, *args, config=None, decision_config=None, **kwargs):
        from ....utils.loading import get_config_selection_kwargs

        selection = get_config_selection_kwargs(kwargs)
        payload, _ = ConfigBase.get_config_dict(src, **selection)
        sidecar = None
        if payload.get("model_type") != "jev":
            settings = _legacy_settings(src, selection)
            if settings is None:
                raise ValueError("Missing decision-head settings")
            sidecar = _JUDGE_HEAD if "judge_config" in settings else _READOUT_HEAD
            if not isinstance(config, JevConfig):
                config = JevConfig(text_config=payload, **settings)
            if decision_config is None:
                decision_config = JevConfig.decision_config(settings, payload)
        else:
            if config is None:
                config = JevConfig.from_dict(payload)
            if decision_config is None:
                decision_config = DecisionConfig.load(src, **selection)
        return super().load(
            src, *args, config=config, decision_config=decision_config, _checkpoint_sidecar=sidecar, **kwargs
        )

    @can_return_tuple
    def forward(self, input_ids, marks, num_options, question_type_ids, labels=None,
                loss_weights=None, num_items_in_batch=None, **kwargs):
        hidden = self.model(input_ids=input_ids, return_dict=True, **kwargs).last_hidden_state
        marks = marks.reshape(input_ids.shape[0], -1)
        rows = hidden[torch.arange(hidden.shape[0], device=hidden.device)[:, None], marks - 1]
        scores = self.proj(rows).float().reshape(-1, self.config.verbalizers)
        if self.config.softcap:
            scores = self.config.softcap * (scores / self.config.softcap).tanh()
        counts, kinds = num_options.flatten(), question_type_ids.flatten()
        starts = kinds.new_tensor([self.config.offsets[key] for key in Question.questions_types])[kinds]
        columns = torch.arange(scores.shape[-1], device=scores.device)
        logits = scores[(columns >= starts[:, None]) & (columns < (starts + counts)[:, None])]
        if labels is None:
            return JevDecisionOutput(logits=logits)
        groups = logits.split(counts.tolist())
        labels = labels.flatten()
        distributions = labels.split(counts.tolist()) if labels.is_floating_point() else None
        total_loss, valid = logits.sum() * 0, 0
        for i, group in enumerate(groups):
            if distributions is not None:
                target = distributions[i]
                if not target.any():
                    continue
            elif labels[i] == -100:
                continue
            else:
                target = F.one_hot(labels[i], group.numel()).to(group.dtype)
            loss = F.kl_div(group.log_softmax(-1), target, reduction="sum")
            if kinds[i] == Question.questions_types.index("score") and group.numel() > 1:
                difference = (group.softmax(-1) - target).cumsum(0)[:-1]
                loss = loss + 0.5 * difference.square().mean()
            total_loss = total_loss + loss * (loss_weights.flatten()[i] if loss_weights is not None else 1)
            valid += 1
        return JevDecisionOutput(loss=total_loss / (max(valid, 1) if num_items_in_batch is None else num_items_in_batch),
                                 logits=logits)


class JevProcessor:
    @classmethod
    def load(cls, src, *, config=None, auth: str | None = None, **kwargs):
        if config is None:
            config = JevConfig.load(src, auth=auth, **kwargs)
        return NativeProcessor.load(src, auth=auth, config=config.text_config, **kwargs)
