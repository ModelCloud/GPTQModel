# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Module-replacement saves must keep the live generation settings (#5387).

``_save_module_replacements`` copies the source checkpoint's auxiliary files and
then rewrites the replaced tensors. It never serialized ``generation_config``,
so a ``max_new_tokens`` edit made on the loaded model disappeared from the
exported checkpoint.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from gptqmodel import ModelBase
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.runtime import GenerationConfig, GenerationMixin
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import QuantizeConfig


class _TinyModel(ModelBase, GenerationMixin):
    def __init__(self) -> None:
        super().__init__(LlamaConfig(num_hidden_layers=1, hidden_size=32, is_decoder=True))
        self.norm = torch.nn.LayerNorm(32)
        self.proj = TorchLinear(
            bits=4,
            group_size=32,
            sym=True,
            desc_act=False,
            in_features=32,
            out_features=32,
            bias=False,
        )

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.proj

    def get_output_embeddings(self) -> None:
        return None


class _DenseModel(_TinyModel):
    """A checkpoint shell that cannot generate."""

    @classmethod
    def can_generate(cls) -> bool:
        return False


def _writer(tmp_path: Path, model_cls=_TinyModel) -> LlamaQModel:
    source = tmp_path / "source"
    source.mkdir()
    model = model_cls()
    model.config.save(source)
    save_file({"proj.weight": torch.ones(32, 32)}, source / "model.safetensors")
    writer = LlamaQModel(
        model=model,
        quantized=True,
        quantize_config=QuantizeConfig(group_size=32, offload_to_disk=False),
        qlinear_kernel=TorchLinear,
        model_local_path=str(source),
    )
    writer._model_free_weight_only_replacements_only = True
    writer._module_replacement_prefixes = {"proj"}
    writer._module_replacement_source = SimpleNamespace(
        root=str(source),
        weight_map={"proj.weight": "model.safetensors"},
    )
    return writer


def test_module_replacement_save_writes_the_live_generation_config(tmp_path):
    writer = _writer(tmp_path)
    writer.model.generation_config = GenerationConfig(max_new_tokens=23)
    output = tmp_path / "saved"

    writer.save(dst=output)

    saved = json.loads((output / "generation_config.json").read_text(encoding="utf-8"))
    assert saved["max_new_tokens"] == 23


def test_module_replacement_save_writes_a_framework_generation_config(tmp_path):
    from transformers import GenerationConfig as FrameworkGenerationConfig

    writer = _writer(tmp_path)
    writer.model.generation_config = FrameworkGenerationConfig(max_new_tokens=23)
    output = tmp_path / "saved"

    writer.save(dst=output)

    saved = json.loads((output / "generation_config.json").read_text(encoding="utf-8"))
    assert saved["max_new_tokens"] == 23


def test_module_replacement_save_does_not_invent_a_generation_config(tmp_path):
    writer = _writer(tmp_path, model_cls=_DenseModel)
    output = tmp_path / "saved"

    writer.save(dst=output)

    assert not (output / "generation_config.json").exists()


def test_module_replacement_index_counts_exact_payload_bytes(tmp_path):
    from safetensors.torch import load_file

    writer = _writer(tmp_path)
    source = tmp_path / "source"
    norm = source / "norm.safetensors"
    save_file({"norm.weight": torch.arange(32)}, norm)
    weight_map = {"proj.weight": "model.safetensors", "norm.weight": norm.name}
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    writer._module_replacement_source.weight_map = weight_map
    output = tmp_path / "saved"

    writer.save(dst=output)

    index = json.loads((output / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "proj.weight" not in index["weight_map"]
    assert index["weight_map"]["norm.weight"] == norm.name
    assert (output / norm.name).read_bytes() == norm.read_bytes()
    payload_bytes = sum(
        load_file(output / shard)[name].nbytes for name, shard in index["weight_map"].items()
    )
    assert index["metadata"]["total_size"] == payload_bytes


def test_endpoint_export_refreshes_source_shards_without_precopy(tmp_path, monkeypatch):
    import shutil

    from safetensors.torch import load_file

    copied = []
    copy2 = shutil.copy2

    def track(source, target, *args, **kwargs):
        if Path(source).suffix == ".safetensors":
            copied.append(Path(source).name)
        return copy2(source, target, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", track)
    output = tmp_path / "saved"
    for value in (1, 2):
        fixture = tmp_path / f"source-{value}"
        fixture.mkdir()
        writer = _writer(fixture)
        source = fixture / "source"
        torch_value = torch.full((32,), float(value))
        save_file({"proj.weight": torch.ones(32, 32), "norm.weight": torch_value}, source / "model.safetensors")
        save_file({"untouched.weight": torch_value + 2}, source / "untouched.safetensors")
        weight_map = {
            "proj.weight": "model.safetensors", "norm.weight": "model.safetensors",
            "untouched.weight": "untouched.safetensors",
        }
        (source / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )
        writer._module_replacement_source.weight_map = weight_map
        writer.model.proj.scales.fill_(value)

        writer.save(dst=output)

        rewritten = load_file(output / "model.safetensors")
        untouched = load_file(output / "untouched.safetensors")
        assert torch.equal(rewritten["norm.weight"], torch_value)
        assert torch.equal(rewritten["proj.scales"], writer.model.proj.scales)
        assert torch.equal(untouched["untouched.weight"], torch_value + 2)
    assert copied == ["untouched.safetensors", "untouched.safetensors"]


def test_endpoint_export_rejects_shadowing_checkpoint_layout_before_writing(tmp_path):
    import pytest

    writer = _writer(tmp_path)
    output = tmp_path / "saved"
    output.mkdir()
    previous = output / "pytorch_model.safetensors"
    save_file({"previous.weight": torch.ones(4)}, previous)
    before = previous.read_bytes()
    with pytest.raises(ValueError, match="another checkpoint layout"):
        writer.save(dst=output)

    assert list(output.iterdir()) == [previous]
    assert previous.read_bytes() == before
