# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for definition paths that must resolve on the built shell.

These are the "definition names a module that moved" failures found while
auditing the definitions after the Inkling ``embed_norm`` fix (#6291).  Each
case builds the real vendored model class from a tiny CPU config and drives the
production resolution path, so a stale name fails here instead of only on the
one checkpoint that happens to exercise the hook.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.lfm2_moe import LFM2MoeQModel
from gptqmodel.models.definitions.qwen3_omni_moe import Qwen3OmniMoeGPTQ
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.models.ports.native.lfm2_moe.modeling_lfm2_moe import Lfm2MoeForCausalLM
from gptqmodel.utils.load_policy import PlacementConfig


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity"


def _tiny_lfm2_moe() -> Lfm2MoeForCausalLM:
    payload = json.loads((FIXTURES / "lfm2_moe.json").read_text(encoding="utf-8"))
    config = CONFIG_MAPPING["lfm2_moe"].from_dict(payload["config"])
    return Lfm2MoeForCausalLM.build(config)


def _stub_definition(cls, model, model_local_path: str = ""):
    instance = object.__new__(cls)
    nn.Module.__init__(instance)
    instance.model = model
    instance.model_local_path = model_local_path
    instance.quantize_config = SimpleNamespace(
        placement=PlacementConfig(device=torch.device("cpu")),
        offload=OffloadConfig(enabled=False, path=None),
    )
    instance._checkpoint_source_lock = threading.RLock()
    instance.checkpoint_source = None
    return instance


def test_lfm2_moe_pre_lm_head_norm_resolves_to_embedding_norm():
    model = _tiny_lfm2_moe()
    # The final norm is the embedding's sibling, not ``model.norm``.
    assert isinstance(model.model.embedding_norm, nn.Module)
    assert not hasattr(model.model, "norm")

    definition = _stub_definition(LFM2MoeQModel, model)
    resolved = definition._resolved_pre_lm_head_norm_candidates()

    assert [name for _, name in resolved] == ["model.embedding_norm"]


class _ThinkerTextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(8, 8)
        self.rotary_emb = nn.Linear(8, 8, bias=False)
        self.layers = nn.ModuleList()


class _ThinkerMultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.rotary_pos_emb = nn.Linear(8, 8, bias=False)
        self.audio_tower = nn.Linear(8, 8, bias=False)


class _Qwen3OmniShell(nn.Module):
    """The native Qwen3-Omni layout: no speaker table on the wrapper."""

    def __init__(self):
        super().__init__()
        self.thinker = nn.Module()
        self.thinker.model = nn.Module()
        self.thinker.model.language_model = _ThinkerTextModel()
        self.thinker.model.visual = _ThinkerMultimodalModel().visual
        self.thinker.model.audio_tower = _ThinkerMultimodalModel().audio_tower


def test_qwen3_omni_hook_ignores_checkpoint_speaker_table(tmp_path):
    # Qwen2.5-Omni has ``load_speakers``; the Qwen3-Omni shell does not.  A
    # checkpoint-local ``spk_dict.pt`` must not send the hook looking for a
    # method that no longer exists.
    (tmp_path / "spk_dict.pt").write_bytes(b"")
    definition = _stub_definition(Qwen3OmniMoeGPTQ, _Qwen3OmniShell(), str(tmp_path))

    definition.pre_quantize_generate_hook_start()
    definition.pre_quantize_generate_hook_end()

    text_model = definition.model.thinker.model.language_model
    assert isinstance(text_model.token_embedding, nn.Embedding)
