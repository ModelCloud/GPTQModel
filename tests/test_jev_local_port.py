# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import JevConfig as ReferenceConfig
from transformers import JevForDecision as ReferenceModel

from gptqmodel.models.definitions.jev import JevQModel
from gptqmodel.models.ports.jev import JevConfig, JevForDecision


def config():
    return {
        "hidden_size": 16, "num_verbalizers": 24, "softcap": 0.6,
        "text_config": {"model_type": "llama", "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
                         "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 1},
    }


@pytest.mark.parametrize("labels", [None, torch.tensor([[0, 1, 2]]), torch.tensor([[0, -100, 1]]),
                                    torch.tensor([[0., 1., 0.1, 0.2, 0.7, 0.25, 0.25, 0.5]])])
def test_decision_logits_and_ranked_loss(labels, tmp_path):
    ref = ReferenceModel(ReferenceConfig(**config())).eval()
    source = tmp_path / "reference"
    ref.save_pretrained(source)
    model = JevQModel.loader.from_pretrained(source)
    assert type(model.model).__module__.startswith("gptqmodel.models.ports.")
    kwargs = {"input_ids": torch.tensor([[3, 2, 5, 7]]), "marks": torch.tensor([[1, 4, 3]]),
                  "num_options": torch.tensor([[2, 3, 3]]), "question_type_ids": torch.tensor([[0, 2, 1]]), "labels": labels}
    expected = ref(**kwargs)
    canonical = tmp_path / "canonical"
    model.save_pretrained(canonical)
    restored = JevQModel.loader.from_pretrained(canonical)
    for candidate in [model, restored]:
        actual = candidate(**kwargs)
        torch.testing.assert_close(actual.logits, expected.logits)
        if labels is not None:
            torch.testing.assert_close(actual.loss, expected.loss)


@pytest.mark.parametrize("primary_has_head_weight", [False, True])
def test_legacy_sidecars_keep_weights_and_calibration(tmp_path, primary_has_head_weight):
    original = JevForDecision(JevConfig(**config())).eval()
    original.model.save_pretrained(tmp_path)
    # Public JEV checkpoint layout: base weights have the model prefix and the head ships separately.
    primary = {f"model.{key}": value.contiguous() for key, value in original.model.state_dict().items()}
    sidecar = {f"proj.{key}": value for key, value in original.proj.state_dict().items()}
    load_kwargs = {}
    if primary_has_head_weight:
        primary["readout.weight"] = original.proj.weight.detach()
        load_kwargs["key_mapping"] = {r"^readout\.weight$": "proj.weight"}
        sidecar["proj.weight"] = original.proj.weight.detach() + 1
    save_file(primary, tmp_path / "model.safetensors")
    labels = [str(i) for i in range(24)]
    labels[:2] = ["false", "true"]
    settings = {"hidden_size": 16, "softcap": 0.6, "slots": {"verbalizers": labels, "num_slots": 24,
                "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]}}}
    (tmp_path / "judge_config.json").write_text(json.dumps(settings))
    (tmp_path / "calibration.json").write_text(json.dumps({"per_kind": {"score": 1.5}}))
    save_file(sidecar, tmp_path / "head.safetensors")
    save_file({"weight": original.proj.weight.detach() + 1}, tmp_path / "readout.safetensors")
    restored = JevQModel.loader.from_pretrained(tmp_path, **load_kwargs)
    for key, expected in original.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], expected)
    assert restored.decision_config.temperature["score"] == 1.5
    assert restored.decision_config.labels["choice"] == labels[8:]


def test_normal_entrypoint_selects_only_the_legacy_decision_subfolder(tmp_path):
    from gptqmodel.utils.hf import load_model_config

    # A task sidecar is meaningful only alongside its own backbone config.
    backbone = {"model_type": "qwen3_5_text", "hidden_size": 16, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 2, "layer_types": ["full_attention"]}
    (tmp_path / "config.json").write_text(json.dumps(backbone))
    folder = tmp_path / "judge"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(backbone))
    (folder / "decision_config.json").write_text(json.dumps({"codes": ["A", "B", "C"], "temperature": 1.2,
                                                            "attention_mode": "noncausal_full_attention"}))
    for trusted in (False, True):
        cfg = load_model_config(tmp_path, subfolder="judge", local_files_only=True, trust_remote_code=trusted)
        assert type(cfg) is JevConfig
        assert cfg.num_verbalizers == 3
        assert cfg.text_config.is_causal is False
        ordinary = load_model_config(tmp_path, local_files_only=True, trust_remote_code=trusted)
        assert ordinary.model_type == "qwen3_5_text" and not isinstance(ordinary, JevConfig)


def test_hub_task_probe_requests_only_selected_metadata(monkeypatch):
    from gptqmodel.models.ports import jev

    calls = []
    monkeypatch.setattr(jev, "cached_file", lambda path, name, **kwargs: calls.append((name, kwargs)))
    assert jev.legacy_config("org/model", {"model_type": "gemma4"}, {"revision": "pinned", "subfolder": "sub",
                                                                    "local_files_only": True}) is None
    assert [name for name, _ in calls] == ["judge_config.json", "decision_config.json"]
    assert all(opts["revision"] == "pinned" and opts["subfolder"] == "sub" and opts["local_files_only"]
               for _, opts in calls)


def test_public_loads_decision_head_without_checkpoint_code(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import GPTQModel

    folder = tmp_path / "selected"
    folder.mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "not_the_selected_model"}))
    params = config()
    params["text_config"]["model_type"] = "qwen2"
    original = JevForDecision(JevConfig(**params)).eval()
    original.model.config.save_pretrained(folder)
    settings = {"codes": [str(i) for i in range(24)], "attention_mode": "causal", "temperature": 1.0}
    (folder / "decision_config.json").write_text(json.dumps(settings))
    save_file({f"model.{key}": value.contiguous() for key, value in original.model.state_dict().items()},
              str(folder / "model.safetensors"))
    save_file({"weight": original.proj.weight.detach()}, str(folder / "readout.safetensors"))
    tokenizer = Tokenizer(models.BPE(unk_token="<pad>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.train_from_iterator(["hello world", "The capital of France is Paris."],
                                  trainer=trainers.BpeTrainer(vocab_size=32, special_tokens=["<pad>"]))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>").save_pretrained(folder)
    raw = json.loads((folder / "config.json").read_text())
    raw["auto_map"] = {"AutoModel": "remote.Hostile"}
    (folder / "config.json").write_text(json.dumps(raw))
    (folder / "remote.py").write_text("raise RuntimeError('checkpoint code executed')")
    loaded = GPTQModel.load(str(tmp_path), subfolder="selected", local_files_only=True, device="cpu",
                            dtype=torch.float32, trust_remote_code=True)
    assert isinstance(loaded, JevQModel)
    assert isinstance(loaded.model, JevForDecision)
    torch.testing.assert_close(loaded.model.proj.weight, original.proj.weight)


@pytest.mark.parametrize("readout_present", [True, False])
def test_legacy_readout_sidecar_direct_loader(tmp_path, readout_present):
    original = JevForDecision(JevConfig(**config())).eval()
    original.model.save_pretrained(tmp_path)
    save_file(
        {"proj.weight": original.proj.weight.detach() + 1, "proj.bias": torch.ones_like(original.proj.bias)},
        tmp_path / "head.safetensors",
    )
    (tmp_path / "decision_config.json").write_text(json.dumps({
        "codes": [str(i) for i in range(24)], "attention_mode": "causal", "temperature": 1.25,
    }))
    if not readout_present:
        with pytest.raises(OSError, match="readout.safetensors"):
            JevQModel.loader.from_pretrained(tmp_path)
        return
    save_file({"weight": original.proj.weight.detach()}, tmp_path / "readout.safetensors")
    restored = JevQModel.loader.from_pretrained(tmp_path)
    for key, expected in original.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[key], expected)
    torch.testing.assert_close(restored.proj.weight, original.proj.weight)
    torch.testing.assert_close(restored.proj.bias, torch.zeros_like(original.proj.bias))
    assert restored.decision_config.temperature["choice"] == 1.25


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_main_checkpoint_head_wins_over_stale_sidecar(tmp_path, corrupt, legacy):
    original = JevForDecision(JevConfig(**config())).eval()
    original.save_pretrained(tmp_path)
    if legacy:
        original.model.config.save_pretrained(tmp_path)
        (tmp_path / "decision_config.json").write_text(json.dumps({
            "codes": [str(i) for i in range(24)], "attention_mode": "causal",
        }))
        sidecar = tmp_path / "readout.safetensors"
        stale = {"weight": original.proj.weight.detach() + 1}
    else:
        sidecar = tmp_path / "head.safetensors"
        stale = {"proj.weight": original.proj.weight.detach() + 1, "proj.bias": torch.ones_like(original.proj.bias)}
    if corrupt:
        sidecar.write_bytes(b"incomplete sidecar")
    else:
        save_file(stale, sidecar)
    restored = JevQModel.loader.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.proj.weight, original.proj.weight)
    torch.testing.assert_close(restored.proj.bias, original.proj.bias)


def test_checkpoint_payload_cannot_declare_sidecar_files(tmp_path):
    original = JevForDecision(JevConfig(**config())).eval()
    original.save_pretrained(tmp_path)
    payload = json.loads((tmp_path / "config.json").read_text())
    payload["extra_files"] = ["intruder.safetensors"]
    (tmp_path / "config.json").write_text(json.dumps(payload))
    (tmp_path / "intruder.safetensors").write_bytes(b"not a safetensors file")
    restored = JevQModel.loader.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.proj.weight, original.proj.weight)
    torch.testing.assert_close(restored.proj.bias, original.proj.bias)
