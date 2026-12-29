# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest

from gptqmodel import GPTQModel, HubConfig, RemoteCodeConfig
from gptqmodel.load_config import apply_load_controls
from gptqmodel.weight_loader import Placement


@pytest.mark.parametrize("name", [
    "revision", "subfolder", "cache_dir", "local_files_only", "force_download",
    "tokenizer_trust_remote_code", "trust_remote_code", "code_revision",
    "offload_dir", "resume_download", "proxies", "_commit_hash", "_fast_init",
    "low_cpu_mem_usage", "weights_only", "use_safetensors", "endpoint", "max_workers",
])
def test_removed_keywords_fail_before_checkpoint_access(tmp_path, name):
    with pytest.raises(TypeError, match=name):
        GPTQModel.load(tmp_path, **{name: None})


@pytest.mark.parametrize("model", [False, True])
@pytest.mark.parametrize("tokenizer", [False, True])
def test_separate_permissions(model, tokenizer):
    kwargs = {}
    remote = RemoteCodeConfig(model=model, tokenizer=tokenizer, revision="code-pin")
    assert apply_load_controls(kwargs, HubConfig(revision="weights-pin"), remote) is model
    assert kwargs == {
        "revision": "weights-pin",
        "code_revision": "code-pin",
        "tokenizer_trust_remote_code": tokenizer,
    }


def test_default_denies_both_permissions():
    kwargs = {}
    assert apply_load_controls(kwargs, None, None) is False
    assert kwargs == {"tokenizer_trust_remote_code": False}


@pytest.mark.parametrize("key", ["model", "tokenizer"])
def test_invalid_permissions(key):
    with pytest.raises(TypeError):
        RemoteCodeConfig(**{key: "False"})


def test_hub_policy(tmp_path):
    kwargs = {}
    apply_load_controls(kwargs, HubConfig(cache_dir=tmp_path, offline=True, max_workers=2), None)
    assert kwargs["cache_dir"] == tmp_path
    assert kwargs["local_files_only"] is True
    assert kwargs["max_workers"] == 2
    with pytest.raises(ValueError, match="offline"):
        HubConfig(offline=True, force=True)
    with pytest.raises(ValueError, match="max_workers"):
        HubConfig(max_workers=0)
    with pytest.raises(TypeError, match="HubConfig"):
        GPTQModel.load(tmp_path, hub={})
    with pytest.raises(TypeError, match="RemoteCodeConfig"):
        GPTQModel.load(tmp_path, remote=True)
    with pytest.raises(TypeError, match="HubConfig"):
        GPTQModel.load(tmp_path, hub=HubConfig(), revision="old")


def test_budget_binding_keeps_offload_directory(tmp_path):
    from torch import nn

    placement = Placement.budget({"cpu": "1GiB"}, offload_dir=tmp_path)
    bound = placement.bind(nn.Linear(8, 8))
    assert bound.offload_dir == str(tmp_path)
