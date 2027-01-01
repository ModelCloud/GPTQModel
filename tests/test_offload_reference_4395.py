# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#4395: untouched base modules must not be re-serialized into the offload dir.

Quantization offloaded ``embed_tokens``/the final norm by writing a byte
identical copy of the source checkpoint tensor. When every module tensor still
matches the already-authenticated source safetensors payload, the module is now
rebound to views of that payload and nothing is written; anything else falls
back to a written, file-backed copy.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import CalibrationConfig, OffloadConfig
from gptqmodel.utils.offload import (
    FILE_BACKED_NAME,
    offload_to_disk,
    release_private_offload_root,
)
from gptqmodel.weight_loader import mapped_bytes
from gptqmodel.weight_loader.filebacked import FILE_BACKED_ATTR
from gptqmodel.weight_loader.source import CheckpointSource


class _Holder(torch.nn.Module):
    def __init__(self, rows: int = 128) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(rows, 64)
        self.model.norm = torch.nn.LayerNorm(64)

    def tie_weights(self) -> None:  # pragma: no cover - interface match
        return None


def _holder(rows: int = 128) -> _Holder:
    torch.manual_seed(4395)
    return _Holder(rows).eval()


def _is_view_of(tensor: torch.Tensor, path) -> bool:
    real = os.path.realpath(path)
    with open("/proc/self/maps", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].strip() == real:
                low, high = (int(v, 16) for v in parts[0].split("-"))
                if low <= tensor.data_ptr() < high:
                    return True
    return False


@pytest.mark.parametrize("canonical_name", [False, True])
def test_reference_offload_writes_nothing_and_stays_bitwise(tmp_path, canonical_name):
    # 4096 x 64 fp32 = 1 MiB: large enough to be a zero-copy view of the source.
    model = _holder(rows=4096)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    source = tmp_path / "model.safetensors"
    save_file(state, str(source))
    expected = model.model.embed_tokens.weight.detach().clone()

    module_name = "model.embed_tokens"
    resolve_source = None
    if canonical_name:
        model.model.token_embedding = model.model.embed_tokens
        del model.model.embed_tokens
        module_name = "model.token_embedding"
        checkpoint_source = CheckpointSource.load(
            src=str(tmp_path), config=SimpleNamespace(), target_model=model
        )
        assert checkpoint_source is not None
        resolve_source = checkpoint_source.resolve_tensor_source

    offload_to_disk(
        module=[module_name],
        model=model,
        disk_path=str(tmp_path),
        source_root=str(tmp_path),
        source_checkpoint=str(source),
        source_tensor_resolver=resolve_source,
    )

    embed = model.get_submodule(module_name)
    # Nothing written: no module directory, no backing file.
    assert not (tmp_path / module_name).exists()
    assert getattr(embed, FILE_BACKED_ATTR, None) == "source"
    assert not embed.weight.is_meta
    # The live weight is a view of the source checkpoint bytes.
    assert mapped_bytes(str(source)) > 0
    assert _is_view_of(embed.weight, source)
    assert torch.equal(embed.weight, expected)


def test_reference_offload_supports_sharded_sources(tmp_path):
    model = _holder()
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    save_file(
        {"model.embed_tokens.weight": state["model.embed_tokens.weight"]},
        str(tmp_path / "shard-0.safetensors"),
    )
    save_file(
        {name: value for name, value in state.items() if name != "model.embed_tokens.weight"},
        str(tmp_path / "shard-1.safetensors"),
    )
    weight_map = {
        name: ("shard-0.safetensors" if name == "model.embed_tokens.weight" else "shard-1.safetensors")
        for name in state
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    expected = model.model.embed_tokens.weight.detach().clone()

    offload_to_disk(
        module=["model.embed_tokens"],
        model=model,
        disk_path=str(tmp_path),
        source_root=str(tmp_path),
    )

    embed = model.model.embed_tokens
    assert not (tmp_path / "model.embed_tokens").exists()
    assert getattr(embed, FILE_BACKED_ATTR, None) == "source"
    assert torch.equal(embed.weight, expected)


def test_reference_offload_falls_back_when_content_differs(tmp_path):
    model = _holder()
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    source = tmp_path / "model.safetensors"
    save_file(state, str(source))
    model.model.embed_tokens.weight.data.add_(1.0)
    expected = model.model.embed_tokens.weight.detach().clone()

    offload_to_disk(
        module=["model.embed_tokens"],
        model=model,
        disk_path=str(tmp_path),
        source_root=str(tmp_path),
        source_checkpoint=str(source),
    )

    module_dir = tmp_path / "model.embed_tokens"
    backing = module_dir / FILE_BACKED_NAME
    assert os.listdir(module_dir) == [FILE_BACKED_NAME]
    assert getattr(model.model.embed_tokens, FILE_BACKED_ATTR, None) == str(backing)
    assert torch.equal(model.model.embed_tokens.weight, expected)


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = (
        "[UNK]", "[PAD]", "<s>", "</s>", "A", "short", "calibration",
        "sentence", "about", "fox", "Another", "moon", ".", "runs",
    )
    inner = Tokenizer(
        models.WordLevel(vocab={word: index for index, word in enumerate(words)}, unk_token="[UNK]")
    )
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=inner,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<s>",
        eos_token="</s>",
    )


def test_quantize_references_source_embedding_in_offload_dir(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import QuantizeConfig

    torch.manual_seed(4395)
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    LlamaForCausalLM(config).save_pretrained(source)
    _tiny_tokenizer().save_pretrained(source)
    from safetensors import safe_open

    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as handle:
        expected_embedding = handle.get_tensor("model.embed_tokens.weight").clone()

    offload_root = tmp_path / "offload"
    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(bits=4, group_size=32, offload=OffloadConfig(enabled=True, path=str(offload_root))),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    model.quantize(
        CalibrationConfig(
            dataset=["A short calibration sentence about a fox. A short calibration sentence about a fox."],
            batch_size=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    try:
        run_root = model._private_offload_run_root
        assert run_root is not None
        # The untouched embedding was rebound to the source checkpoint: no copy
        # was written into the run directory.
        assert not os.path.exists(os.path.join(run_root, "model.token_embedding"))
        embed = model.model.get_input_embeddings()
        assert getattr(embed, FILE_BACKED_ATTR, None) == "source"
        assert torch.equal(embed.weight, expected_embedding)

        model.save(str(saved))
        with safe_open(str(saved / "model.safetensors"), framework="pt", device="cpu") as handle:
            saved_embedding = handle.get_tensor("model.token_embedding.weight")
        assert torch.equal(saved_embedding, expected_embedding)
    finally:
        release_private_offload_root(model)


def test_base_module_offload_reads_indexed_headers_once_per_source(tmp_path, monkeypatch):
    from gptqmodel.utils import offload

    def build_source(root, values):
        root.mkdir()
        weight_map = {}
        for index in range(3):
            shard_name = f"model-{index + 1:05d}-of-00003.safetensors"
            members = dict(list(values.items())[index::3])
            save_file(members, root / shard_name)
            weight_map.update(dict.fromkeys(members, shard_name))
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )

    tracked = []
    original = offload._read_safetensors_header

    def read_header(path):
        tracked.append(path)
        return original(path)

    monkeypatch.setattr(offload, "_read_safetensors_header", read_header)
    model = torch.nn.ModuleDict({f"block{i}": torch.nn.Linear(128, 128, bias=False) for i in range(12)})
    source = tmp_path / "original"
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    build_source(source, expected)
    offload.offload_to_disk(module=list(model), model=model, disk_path=str(tmp_path / "run"), source_root=str(source))

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert all(getattr(module, FILE_BACKED_ATTR) == "source" for module in model.values())
    assert len(tracked) == len(set(tracked)) == 3

    tracked.clear()
    later_source = tmp_path / "different"
    changed = {name: value + 1 for name, value in expected.items()}
    build_source(later_source, changed)
    offload.offload_to_disk(module=list(model), model=model, disk_path=str(tmp_path / "later-run"), source_root=str(later_source))
    assert len(tracked) == len(set(tracked)) == 3
    assert all(getattr(module, FILE_BACKED_ATTR) != "source" for module in model.values())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
