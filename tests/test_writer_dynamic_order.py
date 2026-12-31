# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
from gptqmodel.models.ports.runtime import ModelBase
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import QuantizeConfig, dynamic_get
from gptqmodel.weight_loader.session import CheckpointSession


class _TinyModel(ModelBase):
    def __init__(self) -> None:
        super().__init__(LlamaConfig(num_hidden_layers=1, hidden_size=32))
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


@pytest.fixture
def writer(tmp_path: Path) -> LlamaQModel:
    source = tmp_path / "source"
    source.mkdir()
    model = _TinyModel()
    model.config.save(source)
    save_file({"norm.weight": model.norm.weight.detach()}, source / "model.safetensors")
    return LlamaQModel(
        model=model,
        quantized=True,
        quantize_config=QuantizeConfig(group_size=32, offload=OffloadConfig(enabled=False)),
        qlinear_kernel=TorchLinear,
        model_local_path=str(source),
    )


def test_plain_text_model_keeps_bare_dynamic_head_key(writer: LlamaQModel) -> None:
    """Text models already match vLLM's `lm_head` prefix; do not rewrite it."""

    assert writer.dynamic_module_pattern("lm_head") == "lm_head"
    assert writer.dynamic_module_pattern("embed_tokens") == "embed_tokens"


@pytest.mark.parametrize("embedding_only", [False, True])
@pytest.mark.parametrize(
    "dynamic",
    [
        {r"^proj$": {"bits": 4}, r".*": {"bits": 8}},
        {r"-:^skip$": {}, r"+:^proj$": {"bits": 4}, r".*": {"bits": 8}},
        {},
        None,
    ],
)
def test_dynamic_rule_order_survives_save(
    writer: LlamaQModel,
    tmp_path: Path,
    dynamic: dict | None,
    embedding_only: bool,
) -> None:
    writer.quantize_config = QuantizeConfig(
        group_size=32,
        offload=OffloadConfig(enabled=False),
        dynamic=dynamic,
    )
    output = tmp_path / "saved"
    if embedding_only:
        source = Path(writer.model_local_path)
        save_file({"proj.weight": torch.ones(32, 32)}, source / "model.safetensors")
        writer._module_replacement_prefixes = {"proj"}
        writer._module_replacement_source = CheckpointSession(str(source))
    writer._model_free_weight_only_replacements_only = embedding_only
    writer.save(dst=output)
    saved = json.loads((output / "config.json").read_text())
    quant = json.loads((output / "quantize_config.json").read_text())
    expected = writer.quantize_config.dynamic
    for config in (saved["quantization_config"], quant):
        assert list(config.get("dynamic") or {}) == list(expected or {})
        for name in ("proj", "skip", "other"):
            assert dynamic_get(config.get("dynamic"), name, "bits") == dynamic_get(expected, name, "bits")
    assert saved["hidden_size"] == 32
    assert saved["model_type"] == "llama"
    assert saved["quantization_config"]["group_size"] == quant["group_size"] == 32


@pytest.mark.parametrize("indexed", [False, True])
def test_repeated_module_replacement_save_drops_prior_layout(
    writer: LlamaQModel, tmp_path: Path, indexed: bool
) -> None:
    source = Path(writer.model_local_path)
    # The loader prefers a root single file over an index, so the indexed case
    # must use a sharded name and remove the fixture's `model.safetensors`.
    shard_name = "model-00001-of-00001.safetensors" if indexed else "model.safetensors"
    if indexed:
        (source / "model.safetensors").unlink(missing_ok=True)
    save_file(
        {"proj.weight": torch.ones(2, 2), "norm.weight": writer.model.norm.weight.detach()},
        source / shard_name,
    )
    index_name = "model.safetensors.index.json" if indexed else None
    if index_name:
        (source / index_name).write_text(
            json.dumps({"weight_map": {"proj.weight": shard_name, "norm.weight": shard_name}})
        )
    writer._module_replacement_prefixes = {"proj"}
    writer._model_free_weight_only_replacements_only = True
    # requantize() records the loaded checkpoint as a CheckpointSession (#6473).
    writer._module_replacement_source = CheckpointSession(str(source))
    assert writer._module_replacement_source.index_filename == index_name

    first = torch.nn.Module()
    first.register_buffer("qweight", torch.tensor([1, 2], dtype=torch.int32))
    first.register_buffer("old_scale", torch.tensor([1.0]))
    writer.model.proj = first
    output = tmp_path / "saved"
    writer.save(dst=output)

    # Prove the first save actually wrote the stale layout that the second
    # save must drop from both the shard and the index.
    with safe_open(output / shard_name, framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == {"proj.qweight", "proj.old_scale", "norm.weight"}
    if index_name:
        first_index = json.loads((output / index_name).read_text())
        assert first_index["weight_map"] == {
            "proj.qweight": shard_name,
            "proj.old_scale": shard_name,
            "norm.weight": shard_name,
        }

    second = torch.nn.Module()
    second.register_buffer("qweight", torch.tensor([3, 4], dtype=torch.int32))
    writer.model.proj = second
    writer.save(dst=output)

    with safe_open(output / shard_name, framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == {"proj.qweight", "norm.weight"}
        torch.testing.assert_close(handler.get_tensor("proj.qweight"), second.qweight)
    if index_name:
        saved_index = json.loads((output / index_name).read_text())
        assert saved_index["weight_map"] == {
            "proj.qweight": shard_name,
            "norm.weight": shard_name,
        }
