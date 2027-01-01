# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Nested quantized checkpoints resolve every artifact under ``subfolder``.

`GPTQModel.load(src=path, subfolder="nested")` used to forward ``subfolder`` only to
``AutoConfig.from_pretrained``. The quantize config, the checkpoint shards, and
a relative adapter manifest were all resolved at the repository root, so a
nested checkpoint either failed to load or mixed metadata from two directories.
"""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

import gptqmodel.utils.model as model_utils
from gptqmodel import OffloadConfig
from gptqmodel.models import loader as loader_module
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.loading import resolve_checkpoint_subfolder


def _write_nested_quantize_config(root: Path, bits: int = 4) -> Path:
    nested = root / "nested"
    nested.mkdir()
    QuantizeConfig(bits=bits).save(nested)
    return nested


@pytest.mark.parametrize("filename", ["quantize_config.json", "quant_config.json", "config.json"])
def test_quantize_config_load_honors_subfolder(tmp_path, filename):
    nested = tmp_path / "nested"
    nested.mkdir()
    payload = {"bits": 8, "group_size": 64, "sym": True}
    body = {"quantization_config": payload} if filename == "config.json" else payload
    (nested / filename).write_text(json.dumps(body), encoding="utf-8")

    # The repository root has no config, so success proves the subfolder was used.
    assert not (tmp_path / filename).exists()
    config = QuantizeConfig.load(src=str(tmp_path), subfolder="nested")

    assert config.bits == 8
    assert config.group_size == 64


def test_quantize_config_load_rejects_escaping_subfolder(tmp_path):
    (tmp_path / "checkpoint").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    QuantizeConfig(bits=4).save(outside)

    for subfolder in ("../outside", "nested/../../outside", "/etc", "C:\\checkpoint", "nested\\..\\.."):
        with pytest.raises(ValueError, match="subfolder"):
            QuantizeConfig.load(src=str(tmp_path / "checkpoint"), subfolder=subfolder)


def test_quantize_config_load_rejects_symlinked_subfolder(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    QuantizeConfig(bits=4).save(outside)
    (checkpoint / "nested").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="inside the checkpoint"):
        QuantizeConfig.load(src=str(checkpoint), subfolder="nested")


def test_quantize_config_load_without_subfolder_is_unchanged(tmp_path):
    nested = _write_nested_quantize_config(tmp_path, bits=3)

    assert QuantizeConfig.load(src=str(nested)).bits == 3
    assert QuantizeConfig.load(src=str(nested), subfolder="").bits == 3
    assert QuantizeConfig.load(src=str(nested), subfolder=".").bits == 3


def test_get_checkpoints_resolves_local_subfolder(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "model.safetensors").write_bytes(b"")
    (nested / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )

    is_sharded, archive, basename = model_utils.get_checkpoints(
        str(tmp_path), [".safetensors"], ["model"], subfolder="nested"
    )
    assert is_sharded is True
    assert archive == str(nested / "model.safetensors.index.json")
    assert basename == str(nested / "model")

    (nested / "model.safetensors.index.json").unlink()
    is_sharded, archive, basename = model_utils.get_checkpoints(
        str(tmp_path), [".safetensors"], ["model"], subfolder="nested"
    )
    assert is_sharded is False
    assert archive == str(nested / "model.safetensors")
    assert basename == "model"


def test_get_checkpoints_does_not_fall_back_to_the_repository_root(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="nested"):
        model_utils.get_checkpoints(str(tmp_path), [".safetensors"], ["model"], subfolder="nested")


def test_get_checkpoints_hub_branch_forwards_subfolder(tmp_path, monkeypatch):
    calls = []
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")

    def fake_cached_file(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs.get("subfolder")))
        if filename == "model.safetensors":
            return str(weights)
        return None

    monkeypatch.setattr(model_utils, "cached_file", fake_cached_file)

    is_sharded, archive, _ = model_utils.get_checkpoints(
        "org/repo", [".safetensors"], ["model"], subfolder="nested", revision="abc"
    )

    assert is_sharded is False
    assert archive == str(weights)
    assert calls == [
        ("org/repo", "model.safetensors.index.json", "nested"),
        ("org/repo", "model.safetensors", "nested"),
    ]


def test_resolve_checkpoint_subfolder_narrows_without_normalizing(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").mkdir()

    assert resolve_checkpoint_subfolder(str(tmp_path), None) == str(tmp_path)
    assert resolve_checkpoint_subfolder(str(tmp_path), "") == str(tmp_path)
    assert resolve_checkpoint_subfolder(str(tmp_path), "a/b") == str(tmp_path / "a" / "b")
    assert resolve_checkpoint_subfolder(str(tmp_path), "a//b/") == str(tmp_path / "a" / "b")


def test_shared_checkpoint_selection_materializes_without_model_frameworks(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    script = dedent("""
        import importlib.abc
        import sys
        from pathlib import Path

        class BlockModelFrameworks(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in {"gptqmodel", "transformers", "huggingface_hub", "torch", "datashoal"}:
                    raise AssertionError(f"Unexpected import of {fullname}")

        sys.meta_path.insert(0, BlockModelFrameworks())
        from gptqmodel_torch.checkpoint_paths import CheckpointSelection

        root = Path(sys.argv[1])
        selection = CheckpointSelection.from_kwargs(root, {"subfolder": "nested//", "local_files_only": True})
        local = selection.materialize(root)
        assert local.require_local_path() == str(root / "nested")
        assert local.local_kwargs == {"local_files_only": True}
    """)
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True)


def test_gptqmodel_torch_exports_resolve_lazily():
    script = dedent("""
        import sys

        import gptqmodel_torch

        names = {"KVBitsConfig", "CacheStats", "KVCacheConfig", "RadixConfig", "SealKVConfig", "TurboQuantConfig"}
        assert names <= set(dir(gptqmodel_torch))
        assert not hasattr(gptqmodel_torch, "does_not_exist")
        assert "torch" not in sys.modules, "Discovering package exports loaded torch"
        assert "gptqmodel_torch.kv_codec" not in sys.modules
        assert "gptqmodel_torch.kv_policy" not in sys.modules
        assert "gptqmodel_torch.paged_kv" not in sys.modules

        from gptqmodel_torch import CacheStats, KVBitsConfig, KVCacheConfig, RadixConfig, SealKVConfig, TurboQuantConfig

        codec = sys.modules["gptqmodel_torch.kv_codec"]
        cache = sys.modules["gptqmodel_torch.paged_kv"]
        assert KVBitsConfig is codec.KVBitsConfig
        assert CacheStats is cache.CacheStats
        policy = sys.modules["gptqmodel_torch.kv_policy"]
        assert KVCacheConfig is policy.KVCacheConfig
        assert RadixConfig is policy.RadixConfig
        assert SealKVConfig is policy.SealKVConfig
        assert TurboQuantConfig is policy.TurboQuantConfig
    """)
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True)


def test_loader_resolves_adapter_manifest_under_subfolder(tmp_path, monkeypatch):
    """`GPTQModel.load` must hand the subfolder root to the manifest resolver."""
    from gptqmodel.models.base import BaseQModel

    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "adapter").mkdir()
    (nested / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "sym": True,
                    "adapter": {"name": "lora", "rank": 2, "path": "adapter"},
                },
            }
        ),
        encoding="utf-8",
    )
    seen = {}

    class _Stop(Exception):
        """Abort once the loader has resolved the manifest root."""

    def fake_resolve(path, checkpoint_path):
        seen.update(path=path, checkpoint=checkpoint_path)
        raise _Stop

    monkeypatch.setattr(loader_module, "resolve_checkpoint_adapter_path", fake_resolve)

    with pytest.raises(_Stop):
        BaseQModel._load_quantized(str(tmp_path), subfolder="nested", device="cpu")

    assert seen == {"path": "adapter", "checkpoint": str(nested)}


def _write_nested_llama_checkpoint(root: Path) -> Path:
    """Write a nested checkpoint whose config is only readable via ``subfolder``."""
    nested = root / "nested"
    nested.mkdir()
    (nested / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 8,
                "num_attention_heads": 1,
                "vocab_size": 8,
                "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128},
            }
        ),
        encoding="utf-8",
    )
    return nested


def test_config_load_kwargs_forward_subfolder_and_revision():
    """Model-type detection must read the same config file the loader reads."""
    from gptqmodel.models import auto

    assert auto._get_config_load_kwargs({"subfolder": "nested", "revision": "abc123"}) == {
        "subfolder": "nested",
        "revision": "abc123",
    }
    # An unset option keeps the AutoConfig default instead of forcing None.
    assert auto._get_config_load_kwargs({}) == {}
    assert auto._get_config_load_kwargs({"revision": None}) == {}
    # An explicit empty subfolder means "the repository root" and is preserved.
    assert auto._get_config_load_kwargs({"subfolder": ""}) == {"subfolder": ""}
    # The GGUF selector keeps working alongside the checkpoint selectors.
    assert auto._get_config_load_kwargs(
        {loader_module.INTERNAL_GGUF_FILE_KWARG: "m.gguf", "subfolder": "nested"}
    ) == {"subfolder": "nested", "gguf_file": "m.gguf"}


def test_tokenizer_load_kwargs_forward_subfolder_and_revision():
    from gptqmodel.models import loader as loader_module

    assert loader_module._get_tokenizer_load_kwargs({"subfolder": "nested", "revision": "abc123"}) == {
        "subfolder": "nested",
        "revision": "abc123",
    }
    assert loader_module._get_tokenizer_load_kwargs({}) == {}


def test_public_dispatch_resolves_a_nested_checkpoint_config(tmp_path):
    """The reported failure: public dispatch dropped ``subfolder`` before the loader.

    With only ``nested/config.json`` present, dispatch raised
    ``ValueError: Unrecognized model in <root>`` because ``_get_config_load_kwargs``
    returned ``{}`` for ``{"subfolder": "nested"}``. The assertion is on that
    specific failure mode: any later error (missing weights or tokenizer files)
    is outside the dispatch contract being pinned here.
    """
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    _write_nested_llama_checkpoint(tmp_path)
    assert not (tmp_path / "config.json").exists()

    try:
        GPTQModel.load(str(tmp_path), hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"))
    except Exception as exc:  # noqa: BLE001 - the message is the assertion
        assert "Unrecognized model" not in str(exc), exc


def test_loader_forwards_subfolder_and_revision_to_the_tokenizer(tmp_path, monkeypatch):
    """The tokenizer must come from the same directory and revision as the weights."""
    from gptqmodel.models.base import BaseQModel

    _write_nested_llama_checkpoint(tmp_path)
    seen = {}

    class _Stop(Exception):
        """Abort once the loader has reached the tokenizer stage."""

    def fake_tokenizer(path, **kwargs):
        seen.update(path=path, kwargs=kwargs)
        raise _Stop

    monkeypatch.setattr(loader_module, "load_tokenizer", fake_tokenizer)

    with pytest.raises(_Stop):
        BaseQModel._load_quantized(str(tmp_path), subfolder="nested", revision="abc123", device="cpu")

    assert seen["path"] == str(tmp_path)
    assert seen["kwargs"]["subfolder"] == "nested"
    assert seen["kwargs"]["revision"] == "abc123"


def test_public_dispatch_rejects_an_escaping_subfolder(tmp_path):
    """An escaping subfolder is refused before any config read."""
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization_config": {"quant_method": "gptq"}}),
        encoding="utf-8",
    )

    for subfolder in ("../outside", "/etc", "C:\\checkpoint", "nested\\..\\.."):
        with pytest.raises(ValueError, match="subfolder"):
            GPTQModel.load(str(checkpoint), hub=HubConfig(subfolder=subfolder), placement=PlacementConfig(device="cpu"))


def test_normalize_checkpoint_subfolder_canonicalizes_without_touching_the_root():
    from gptqmodel.utils.loading import normalize_checkpoint_subfolder

    assert normalize_checkpoint_subfolder(None) == ""
    assert normalize_checkpoint_subfolder("") == ""
    assert normalize_checkpoint_subfolder(".") == ""
    assert normalize_checkpoint_subfolder("a/b") == "a/b"
    assert normalize_checkpoint_subfolder("a//b/") == "a/b"
    with pytest.raises(ValueError, match="subfolder"):
        normalize_checkpoint_subfolder("../x")


def _selection_checkpoint_dir(root, subfolder):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    root.mkdir(parents=True, exist_ok=True)
    if subfolder:
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
        )
        LlamaForCausalLM(config).save(dst=root)
    return root / subfolder


@pytest.mark.cpu
@pytest.mark.parametrize("subfolder", ["", "nested"])
def test_public_resave_keeps_selected_config_and_exact_checkpoint(tmp_path, subfolder):
    import torch
    from test_resave_preserves_checkpoint_dtypes_4379 import CALIBRATION, _shard_tensors, _tiny_source

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, PlacementConfig

    source = tmp_path / "source"
    selected = _selection_checkpoint_dir(source, subfolder)
    torch.manual_seed(417)
    _tiny_source(selected)
    qcfg = QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), hub=HubConfig(subfolder=subfolder), quantization=qcfg, backend=BACKEND.GPTQ_TORCH)
    assert model.model.config.hidden_size == 32
    assert Path(model.model_local_path) == selected
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)
    ids = torch.tensor([[1, 7, 4, 9, 2]])
    with torch.inference_mode():
        expected_logits = model.model(ids).logits.clone()
    assert torch.isfinite(expected_logits).all()

    first_root = tmp_path / "packed"
    first = _selection_checkpoint_dir(first_root, subfolder)
    model.save(str(first))
    expected = _shard_tensors(first)
    assert any(key.endswith(".qweight") and value[1].any() for key, value in expected.items())
    assert "model.token_embedding.weight" in expected
    assert "model.norm.weight" in expected

    for generation in range(2):
        load = GPTQModel.load
        model = load(
            str(first_root), hub=HubConfig(subfolder=subfolder), backend=BACKEND.GPTQ_TORCH, device="cpu", dtype=torch.bfloat16
        )
        assert not hasattr(model.model, "_model_init_kwargs")
        assert model.model.config.hidden_size == 32
        assert Path(model.model_local_path) == first
        with torch.inference_mode():
            torch.testing.assert_close(model.model(ids).logits, expected_logits, rtol=0, atol=0)

        output_root = tmp_path / f"resaved-{generation}"
        output = _selection_checkpoint_dir(output_root, subfolder)
        if generation == 1:
            live_state = {name: tensor.detach().clone() for name, tensor in model.model.state_dict().items()}
            config_file = first / "config.json"
            original_config = config_file.read_bytes()
            failed_save = output
            config_file.write_text("{broken config", encoding="utf-8")
            try:
                with pytest.raises(OSError, match="JSON"):
                    model.save(str(failed_save))
            finally:
                config_file.write_bytes(original_config)
            assert not list(failed_save.glob("*.safetensors"))
            for name, tensor in model.model.state_dict().items():
                assert torch.equal(tensor, live_state[name]), name
            with torch.inference_mode():
                torch.testing.assert_close(model.model(ids).logits, expected_logits, rtol=0, atol=0)

        model.save(str(output))
        assert model.model.config.hidden_size == 32
        actual = _shard_tensors(output)
        assert actual.keys() == expected.keys()
        for name, (dtype, payload) in expected.items():
            assert actual[name][0] == dtype, name
            assert torch.equal(actual[name][1], payload), name
        with torch.inference_mode():
            torch.testing.assert_close(model.model(ids).logits, expected_logits, rtol=0, atol=0)
        first_root, first = output_root, output

    reloaded = GPTQModel.load(
        str(first_root), hub=HubConfig(subfolder=subfolder), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16)
    )
    with torch.inference_mode():
        torch.testing.assert_close(reloaded.model(ids).logits, expected_logits, rtol=0, atol=0)


@pytest.mark.cpu
def test_public_source_retains_config_selection_without_model_init_state(tmp_path):
    import torch
    from test_resave_preserves_checkpoint_dtypes_4379 import _tiny_source

    from gptqmodel import DtypeConfig, GPTQModel, HubConfig, PlacementConfig

    source = tmp_path / "source"
    selected = _selection_checkpoint_dir(source, "nested")
    _tiny_source(selected)
    model = GPTQModel.load(
        str(source),
        hub=HubConfig(subfolder="nested", revision="pinned-source", offline=True),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        quantization=QuantizeConfig(bits=4, group_size=32, offload=OffloadConfig(enabled=False)),
    )
    del model.model._model_init_kwargs
    assert model._config_load_kwargs == {
        "subfolder": "nested",
        "revision": "pinned-source",
        "local_files_only": True,
    }


@pytest.mark.cpu
@pytest.mark.parametrize("trust", [False, True])
def test_writer_reads_retained_gguf_metadata_from_pinned_source(tmp_path, monkeypatch, trust):
    from test_local_model_loading import _gguf_config
    from test_resave_preserves_checkpoint_dtypes_4379 import _tiny_source

    from gptqmodel import GPTQModel, PlacementConfig
    from gptqmodel.models import writer
    pytest.importorskip("gguf", reason="Transformers' GGUF loader needs the gguf package")
    source = _tiny_source(tmp_path / "snapshot")
    (source / "nested").mkdir()
    _gguf_config(source / "nested" / "selected.gguf")
    model = GPTQModel.load(str(source), placement=PlacementConfig(device="cpu"))
    selection = {
        "subfolder": "nested",
        "revision": "pinned-source",
        "gguf_file": "selected.gguf",
        "proxies": {"https": "https://original.invalid"},
    }
    wrapped = type(model)(
        model.model,
        quantized=False,
        quantization=None,
        tokenizer=model.tokenizer,
        model_local_path=str(source),
        trust_remote_code=trust,
        config_load_kwargs=selection,
    )
    selection["subfolder"] = "wrong-after-construction"
    selection["proxies"]["https"] = "https://changed.invalid"
    assert wrapped._config_load_kwargs["subfolder"] == "nested"
    assert wrapped._config_load_kwargs["proxies"]["https"] == "https://original.invalid"

    calls = []
    resolve = writer.resolve_trust_remote_code
    load_config = writer.load_model_config

    def observed_resolve(path, **kwargs):
        calls.append((path, kwargs))
        return resolve(path, **kwargs)

    def observed_config(path, **kwargs):
        calls.append((path, kwargs))
        return load_config(path, **kwargs)

    class ConfigReached(Exception):
        pass

    def stop_at_model(config, **kwargs):
        assert config.model_type == "llama"
        assert config.hidden_size == 16  # GGUF metadata, not the root JSON's 32.
        raise ConfigReached

    monkeypatch.setattr(writer, "resolve_trust_remote_code", observed_resolve)
    monkeypatch.setattr(writer, "load_model_config", observed_config)
    monkeypatch.setattr(wrapped.loader, "build", stop_at_model)
    with pytest.raises(ConfigReached):
        wrapped.get_model_with_quantize(QuantizeConfig(bits=4, group_size=32), str(source))
    assert len(calls) == 2
    for index, (path, kwargs) in enumerate(calls):
        assert path == str(source)
        assert kwargs == {**wrapped._config_load_kwargs, "trust_remote_code": trust if index == 0 else False}

def test_quantize_config_load_reports_missing_config(tmp_path):
    with pytest.raises(ValueError) as exc:
        QuantizeConfig.load(src=str(tmp_path))

    message = str(exc.value)
    assert str(tmp_path) in message
    for filename in ("quantize_config.json", "quant_config.json", "config.json"):
        assert filename in message


def test_quantize_config_load_keeps_parse_errors(tmp_path):
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        QuantizeConfig.load(src=str(tmp_path))


# --------------------------------------------------------------------------- #
# Multimodal processors follow the same subfolder as the config and weights.
#
# `GPTQModel.load(parent, subfolder="nested")` forwards `subfolder` to the
# Transformers model loader but used to construct the wrapper with the
# repository root. `BaseQModel.__init__` then called
# `Processor.load(src=root)`, so a checkpoint stored entirely under
# `parent/nested` either raised "Unrecognized processing class" or silently
# used an unrelated root processor. The fixtures below put a different valid
# processor at the root so a silent fallback cannot pass.
# --------------------------------------------------------------------------- #

_GEMMA3_SPECIAL_TOKENS = {
    "boi_token": "<start_of_image>",
    "eoi_token": "<end_of_image>",
    "image_token": "<image_soft_token>",
}


def _gemma3_wordlevel_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    from gptqmodel.models.ports.runtime import TokenizersBackend

    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3, "hello": 4, "world": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return TokenizersBackend(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        extra_special_tokens=_GEMMA3_SPECIAL_TOKENS,
    )


def _write_gemma3_processor(directory: Path, *, image_seq_length: int) -> None:
    """Write a valid Gemma3 processor whose marker is `image_seq_length`."""
    from gptqmodel.models.ports.native.gemma3.image_processing_pil_gemma3 import Gemma3ImageProcessorPil
    from gptqmodel.models.ports.native.gemma3.processing_gemma3 import Gemma3Processor

    directory.mkdir(parents=True, exist_ok=True)
    processor = Gemma3Processor(
        # The PIL backend keeps the fixture usable in CPU images without
        # torchvision; Processor selects it automatically on load.
        image_processor=Gemma3ImageProcessorPil(size={"height": 28, "width": 28}),
        tokenizer=_gemma3_wordlevel_tokenizer(),
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
        image_seq_length=image_seq_length,
    )
    processor.save(dst=directory)


def _write_gemma3_checkpoint(
    directory: Path,
    *,
    hidden_size: int = 16,
    image_seq_length: int = 4,
    seed: int = 0,
) -> None:
    """Write a tiny local Gemma3 VL checkpoint with its processor files."""
    import torch

    from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3Config
    from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3ForConditionalGeneration

    config = Gemma3Config(
        text_config={
            "vocab_size": 512,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "sliding_window": 32,
            "layer_types": ["full_attention"],
            "pad_token_id": 3,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        mm_tokens_per_image=4,
    )
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    Gemma3ForConditionalGeneration(config).save(dst=directory)
    _write_gemma3_processor(directory, image_seq_length=image_seq_length)


def _quantize_gemma3(source: Path, destination: Path) -> None:
    """Quantize the tiny checkpoint on CPU and save it under `destination`."""
    import torch

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig

    wrapped = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4,
            group_size=-1,
            desc_act=False,
            sym=True,
            placement=PlacementConfig(device="cpu"),
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 8), dtype=torch.long),
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.save(destination)
    # Saving copies the checkpoint's own processor files; rewrite them so the
    # nested processor is the marker the assertion reads.
    _write_gemma3_processor(destination, image_seq_length=4)


def test_public_load_reads_the_processor_from_the_requested_subfolder(tmp_path):
    """The dense loader must hand the wrapper the selected checkpoint directory."""
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig, Processor

    nested = tmp_path / "nested"
    _write_gemma3_checkpoint(nested)
    # A different valid processor at the root: a silent root fallback returns
    # `image_seq_length=8` instead of raising.
    _write_gemma3_processor(tmp_path, image_seq_length=8)

    # Check that the native processor loader resolves the nested processor.
    assert Processor.load(src=tmp_path, auth="fixture-credential", subfolder="nested").image_seq_length == 4

    direct = GPTQModel.load(str(nested), placement=PlacementConfig(device="cpu"))
    assert direct.processor.image_seq_length == 4

    selected = GPTQModel.load(str(tmp_path), hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"))
    assert selected.processor.image_seq_length == 4


def test_quantized_load_reads_the_processor_from_the_requested_subfolder(tmp_path):
    """`GPTQModel.load` must hand the wrapper the same directory it reads tensors from."""
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    parent = tmp_path / "parent"
    nested = parent / "nested"
    source = tmp_path / "source"
    _write_gemma3_checkpoint(source)
    _quantize_gemma3(source, nested)
    _write_gemma3_processor(parent, image_seq_length=8)

    loaded = GPTQModel.load(str(parent), hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"))

    assert loaded.processor.image_seq_length == 4


# --------------------------------------------------------------------------- #
# One immutable selection: direct-child and root-plus-subfolder loads are the
# same checkpoint for every consumer.
# --------------------------------------------------------------------------- #


def _write_dense_llama_checkpoint(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def distinguishable_gemma3_pair(tmp_path):
    """Valid but distinguishable checkpoints at the root and under ``nested``."""
    root = tmp_path / "repository"
    child = root / "nested"
    _write_gemma3_checkpoint(root, hidden_size=16, image_seq_length=8, seed=11)
    _write_gemma3_checkpoint(child, hidden_size=32, image_seq_length=4, seed=22)
    return root, child


def test_checkpoint_selection_exposes_two_views_and_redacts_credentials(tmp_path):
    from gptqmodel.utils.loading import CONFIG_SELECTION_KWARGS, CheckpointSelection
    from gptqmodel_torch.checkpoint_paths import CONFIG_SELECTION_KWARGS as SHARED_CONFIG_SELECTION_KWARGS
    from gptqmodel_torch.checkpoint_paths import CheckpointSelection as SharedCheckpointSelection

    assert CONFIG_SELECTION_KWARGS is SHARED_CONFIG_SELECTION_KWARGS
    assert CheckpointSelection is SharedCheckpointSelection
    child = tmp_path / "nested"
    child.mkdir()
    source_kwargs = {
        "subfolder": "nested//",
        "revision": "rev1",
        "local_files_only": True,
        "token": "hf_secret",
        "proxies": {"https": "https://proxy.invalid"},
    }
    selection = CheckpointSelection.from_kwargs("org/repo", source_kwargs)

    assert selection.subfolder == "nested"
    assert selection.revision == "rev1"
    assert selection.hub_kwargs == {
        "subfolder": "nested",
        "revision": "rev1",
        "local_files_only": True,
        "token": "hf_secret",
        "proxies": {"https": "https://proxy.invalid"},
    }
    # Transport credentials stay in memory; a wrapper never persists them.
    assert "token" not in selection.persisted_kwargs
    assert "hf_secret" not in repr(selection)

    local = selection.materialize(tmp_path)
    assert local.local_path == str(child)
    # The narrowed path view never carries the subfolder a second time.
    assert "subfolder" not in local.local_kwargs
    assert local.local_kwargs["revision"] == "rev1"

    # The record is immutable; a consumer cannot mutate the selection in place.
    local.hub_kwargs["subfolder"] = "changed"
    assert selection.subfolder == "nested"
    source_kwargs["proxies"]["https"] = "https://changed.invalid"
    assert selection.hub_kwargs["proxies"]["https"] == "https://proxy.invalid"
    selection.hub_kwargs["proxies"]["https"] = "https://changed.invalid"
    assert selection.hub_kwargs["proxies"]["https"] == "https://proxy.invalid"

    with pytest.raises(ValueError, match="subfolder"):
        CheckpointSelection.from_kwargs("org/repo", {"subfolder": "../escape"})


def test_root_only_selection_keeps_the_root_as_both_views(tmp_path):
    from gptqmodel.utils.loading import CheckpointSelection

    selection = CheckpointSelection.from_kwargs(str(tmp_path), {})
    local = selection.materialize(tmp_path)

    assert local.subfolder == ""
    assert local.hub_kwargs == {}
    assert local.local_kwargs == {}
    assert local.local_path == str(tmp_path)


def test_local_files_only_sidecar_probe_never_lists_the_repository(monkeypatch):
    """An offline lookup policy must not turn a sidecar probe into a remote listing."""
    from huggingface_hub import constants as hub_constants

    from gptqmodel.models import auto as auto_module

    seen = []

    def forbidden(*args, **kwargs):
        raise AssertionError("local_files_only probe must not list the repository")

    def cached(repo_id, filename, *, subfolder, revision):
        seen.append((repo_id, filename, subfolder, revision))
        return filename == "quantize_config.json"

    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(auto_module, "list_repo_files", forbidden)
    monkeypatch.setattr(auto_module, "_cached_sidecar_exists", cached)

    assert (
        auto_module._has_legacy_quant_sidecar(
            "org/tiny",
            {"subfolder": "gptq", "revision": "rev1", "local_files_only": True},
            treat_as_local_path=False,
        )
        is True
    )
    assert seen == [("org/tiny", "quantize_config.json", "gptq", "rev1")]

    monkeypatch.setattr(auto_module, "_cached_sidecar_exists", lambda *a, **k: False)
    assert (
        auto_module._has_legacy_quant_sidecar(
            "org/tiny",
            {"subfolder": "gptq", "revision": "rev1", "local_files_only": True},
            treat_as_local_path=False,
        )
        is False
    )


def test_remote_sidecar_probe_lists_the_pinned_revision(monkeypatch):
    """A Hub probe must list the requested revision and match the subfolder."""
    from huggingface_hub import constants as hub_constants

    from gptqmodel.models import auto as auto_module

    seen = []

    def list_repo_files(repo_id, revision=None):
        seen.append((repo_id, revision))
        return ["config.json", "gptq/quantize_config.json"]

    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(auto_module, "list_repo_files", list_repo_files)

    assert (
        auto_module._has_legacy_quant_sidecar(
            "org/tiny",
            {"subfolder": "gptq", "revision": "rev1"},
            treat_as_local_path=False,
        )
        is True
    )
    assert seen == [("org/tiny", "rev1")]


def test_legacy_sidecar_dispatch_follows_the_selected_checkpoint(tmp_path, monkeypatch):
    """The root sidecar must not select a nested dense checkpoint, and vice versa."""
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    root_sidecar = tmp_path / "root-sidecar"
    _write_dense_llama_checkpoint(root_sidecar)
    _write_dense_llama_checkpoint(root_sidecar / "dense")
    (root_sidecar / "quantize_config.json").write_text(
        json.dumps({"bits": 4, "group_size": 32}), encoding="utf-8"
    )

    child_sidecar = tmp_path / "child-sidecar"
    _write_dense_llama_checkpoint(child_sidecar)
    _write_dense_llama_checkpoint(child_sidecar / "gptq")
    (child_sidecar / "gptq" / "quantize_config.json").write_text(
        json.dumps({"bits": 4, "group_size": 32}), encoding="utf-8"
    )

    class _Loaded:
        def log_budget(self):
            return None

    calls = {"quantized": [], "dense": []}

    def _quantized(**kwargs):
        calls["quantized"].append(kwargs)
        return _Loaded()

    def _dense(**kwargs):
        calls["dense"].append(kwargs)
        return _Loaded()

    from types import SimpleNamespace

    definition = SimpleNamespace(_load_source=_dense, _load_quantized=_quantized)
    monkeypatch.setattr("gptqmodel.models.auto.check_and_get_model_definition", lambda *a, **kw: definition)

    GPTQModel.load(str(root_sidecar), hub=HubConfig(subfolder="dense"), placement=PlacementConfig(device="cpu"))
    assert calls["quantized"] == []
    assert calls["dense"]

    calls["quantized"].clear()
    calls["dense"].clear()
    GPTQModel.load(str(child_sidecar), hub=HubConfig(subfolder="gptq"), placement=PlacementConfig(device="cpu"))
    assert calls["dense"] == []
    assert calls["quantized"][0]["subfolder"] == "gptq"


def test_quantized_weight_reader_receives_the_selected_directory(tmp_path, monkeypatch):
    """Filesystem-only readers get the selected directory, never root + subfolder."""
    from gptqmodel import BACKEND
    from gptqmodel.models.base import BaseQModel

    root = tmp_path / "repository"
    root.mkdir()
    child = _write_nested_llama_checkpoint(root)
    seen = {}

    class _Stop(Exception):
        pass

    def fake_get_checkpoints(src, extensions, possible_model_basenames, **kwargs):
        seen.update(path=src, kwargs=kwargs)
        raise _Stop

    monkeypatch.setattr(loader_module, "get_checkpoints", fake_get_checkpoints)
    monkeypatch.setattr(loader_module, "load_tokenizer", lambda *_a, **_k: object())

    with pytest.raises(_Stop):
        BaseQModel._load_quantized(
            str(root),
            subfolder="nested",
            backend=BACKEND.GPTQ_TORCH,
            device="cpu",
        )

    assert seen["path"] == str(child)
    assert "subfolder" not in seen["kwargs"]


def test_native_floatx_probe_receives_the_selected_directory(tmp_path, monkeypatch):
    """The sidecar probe must inspect the selected directory, not the parent."""
    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    root = tmp_path / "repository"
    root.mkdir()
    child = _write_dense_llama_checkpoint(root / "nested")
    seen = {}

    class _Stop(Exception):
        pass

    def fake_configure(config, quantization, *, device, model_local_path=None, model_dtype=None):
        seen["path"] = model_local_path
        raise _Stop

    monkeypatch.setattr(
        loader_module, "configure_native_floatx_source_quantization", fake_configure
    )

    with pytest.raises(_Stop):
        GPTQModel.load(
            str(root),
            hub=HubConfig(subfolder="nested"),
            placement=PlacementConfig(device="cpu"),
            quantization=QuantizeConfig(
                bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)
            ),
        )

    assert seen["path"] == str(child)


@pytest.mark.cpu
def test_direct_child_and_root_subfolder_load_the_same_dense_checkpoint(
    distinguishable_gemma3_pair,
):
    import torch

    from gptqmodel import GPTQModel, HubConfig, PlacementConfig

    root, child = distinguishable_gemma3_pair
    root_only = GPTQModel.load(str(root), placement=PlacementConfig(device="cpu"))
    assert root_only.processor.image_seq_length == 8
    assert root_only.model.config.text_config.hidden_size == 16
    assert Path(root_only.model_local_path) == root

    direct = GPTQModel.load(str(child), placement=PlacementConfig(device="cpu"))
    selected = GPTQModel.load(str(root), hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"))

    assert type(direct) is type(selected)
    assert direct.loader is selected.loader
    assert direct.processor.image_seq_length == 4
    assert selected.processor.image_seq_length == 4
    assert direct.model.config.text_config.hidden_size == 32
    assert selected.model.config.text_config.hidden_size == 32
    assert Path(direct.model_local_path) == child
    assert Path(selected.model_local_path) == child

    direct_state = direct.model.state_dict()
    selected_state = selected.model.state_dict()
    assert direct_state.keys() == selected_state.keys()
    for name, tensor in direct_state.items():
        assert torch.equal(tensor, selected_state[name]), name


@pytest.mark.cpu
def test_direct_child_and_root_subfolder_load_the_same_quantized_checkpoint(tmp_path):
    import torch

    from gptqmodel import BACKEND, GPTQModel, HubConfig, PlacementConfig

    root = tmp_path / "repository"
    child = root / "nested"
    # A valid but different dense checkpoint at the root: a root fallback would
    # change the processor marker, the text width and every tensor.
    _write_gemma3_checkpoint(root, hidden_size=16, image_seq_length=8, seed=11)
    source = tmp_path / "source"
    _write_gemma3_checkpoint(source, hidden_size=32, image_seq_length=4, seed=22)
    _quantize_gemma3(source, child)

    direct = GPTQModel.load(
        str(child), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu")
    )
    selected = GPTQModel.load(
        str(root),
        hub=HubConfig(subfolder="nested"),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cpu"),
    )

    assert type(direct) is type(selected)
    assert direct.processor.image_seq_length == 4
    assert selected.processor.image_seq_length == 4
    assert Path(direct.model_local_path) == child
    assert Path(selected.model_local_path) == child
    assert type(direct.model.model.language_model.layers[0].self_attn.q) is type(
        selected.model.model.language_model.layers[0].self_attn.q
    )

    direct_state = direct.model.state_dict()
    selected_state = selected.model.state_dict()
    assert direct_state.keys() == selected_state.keys()
    for name, tensor in direct_state.items():
        assert torch.equal(tensor, selected_state[name]), name

    # Re-save through the selected load, then reload both spellings of the
    # saved checkpoint. The writer must reopen the same selection it loaded.
    out_root = tmp_path / "resaved"
    out = out_root / "nested"
    _write_gemma3_checkpoint(out_root, hidden_size=16, image_seq_length=8, seed=33)
    selected.save(str(out))

    reloaded_direct = GPTQModel.load(
        str(out), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu")
    )
    reloaded_selected = GPTQModel.load(
        str(out_root),
        hub=HubConfig(subfolder="nested"),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    assert reloaded_direct.processor.image_seq_length == 4
    assert reloaded_selected.processor.image_seq_length == 4
    reloaded_state = reloaded_direct.model.state_dict()
    selected_reloaded_state = reloaded_selected.model.state_dict()
    assert reloaded_state.keys() == selected_reloaded_state.keys()
    for name, tensor in reloaded_state.items():
        assert torch.equal(tensor, selected_reloaded_state[name]), name
