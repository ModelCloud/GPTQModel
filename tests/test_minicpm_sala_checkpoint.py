# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-SALA public loader, strict translation, and standalone isolation."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.minicpm_sala import MiniCPMSALAConfig
from gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala import (
    MiniCPMSALAForCausalLM,
)
from gptqmodel.weight_loader import safe_open


REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cleanroom" / "minicpm_sala"
CASES = ("hybrid", "sparse", "grouped")
RELEASED_FRAGMENTS = (
    "embed_tokens",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "o_gate",
    "z_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _copy_source(case, destination):
    source = FIXTURES / case
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "config.json", destination / "config.json")
    shutil.copy(source / "weights.safetensors", destination / "model.safetensors")
    return destination


@pytest.mark.parametrize("case", CASES)
def test_public_loader_strict_and_canonical_roundtrip(tmp_path, case):
    source = _copy_source(case, tmp_path / "source")
    loader = MODEL_MAP["minicpm_sala"].loader
    config = loader.load_config(str(source))
    assert isinstance(config, MiniCPMSALAConfig)
    assert config.model_type == "minicpm_sala"
    assert config.layer_types == [
        "full_attention" if index == 0 else "linear_attention"
        for index in range(config.num_hidden_layers)
    ]

    model, info = loader.from_pretrained(
        str(source),
        dtype=torch.float32,
        output_loading_info=True,
    )
    assert type(model) is MiniCPMSALAForCausalLM
    assert info == {
        "missing_keys": set(),
        "unexpected_keys": set(),
        "mismatched_keys": set(),
        "error_msgs": [],
    }
    state = model.state_dict()
    assert "model.token_embedding.weight" in state
    assert "model.final_layernorm.weight" in state
    assert "model.layers.0.self_attn.q.weight" in state
    assert ("model.layers.0.self_attn.gate.weight" in state) == (case != "grouped")
    assert "model.layers.0.mlp.gate.weight" in state
    assert "model.embed_tokens.weight" not in state
    assert "model.layers.0.self_attn.q_proj.weight" not in state

    destination = tmp_path / "saved"
    model.save_pretrained(str(destination))
    with safe_open(
        str(destination / "model.safetensors"), framework="pt", device="cpu"
    ) as reader:
        saved_keys = set(reader.keys())
    assert saved_keys == set(state)
    assert not any(fragment in key for key in saved_keys for fragment in RELEASED_FRAGMENTS)

    reloaded, reload_info = loader.from_pretrained(
        str(destination),
        dtype=torch.float32,
        output_loading_info=True,
    )
    assert reload_info == {
        "missing_keys": set(),
        "unexpected_keys": set(),
        "mismatched_keys": set(),
        "error_msgs": [],
    }
    for key, value in state.items():
        torch.testing.assert_close(
            reloaded.state_dict()[key], value, atol=0, rtol=0
        )


def test_hostile_auto_map_is_ignored(tmp_path):
    source = _copy_source("hybrid", tmp_path / "source")
    config_path = source / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {
        "AutoConfig": "untrusted_remote.MiniCPMSALAConfig",
        "AutoModelForCausalLM": "untrusted_remote.MiniCPMSALAForCausalLM",
    }
    config_path.write_text(json.dumps(payload))
    loader = MODEL_MAP["minicpm_sala"].loader
    config = loader.load_config(str(source))
    assert isinstance(config, MiniCPMSALAConfig)
    model, info = loader.from_pretrained(
        str(source),
        dtype=torch.float32,
        output_loading_info=True,
    )
    assert isinstance(model, MiniCPMSALAForCausalLM)
    assert not info["missing_keys"] and not info["unexpected_keys"]


def test_notice_preserves_required_attribution():
    notice = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel"
        / "models"
        / "ports"
        / "minicpm_sala"
        / "NOTICE"
    ).read_text()
    for fragment in (
        "openbmb/MiniCPM-SALA",
        "9180fe1db74f71fb81bc7105efe88f6b19c959b0",
        "OpenBMB Team 2025",
        "ModelCloud.ai 2026",
        "Apache-2.0",
        "29148046773a8a083a690323479c9636fbdffc4e",
        "215710f142d1b4e64bd996da585a7fbb824469e9",
        "322e4b985df40a7e7624a41e96d6273efe058a4a",
        "ed98dfc9c14bec7ecdb504eccb4f952695551bc2",
        "2509.24663",
        "2405.17381",
    ):
        assert fragment in notice


def test_public_load_and_forward_without_transformers(tmp_path):
    source = _copy_source("hybrid", tmp_path / "source")
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel.models.auto import MODEL_MAP

        loader = MODEL_MAP["minicpm_sala"].loader
        assert "gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala" not in sys.modules
        model, info = loader.from_pretrained(
            sys.argv[1], dtype=torch.float32, output_loading_info=True
        )
        assert not info["missing_keys"] and not info["unexpected_keys"]
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=False)
        assert output.logits.shape == (1, 4, 53)
        assert torch.isfinite(output.logits).all()
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_MINICPM_SALA_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(source)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_MINICPM_SALA_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
