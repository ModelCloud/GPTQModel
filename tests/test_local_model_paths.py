import copy
import json
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import IncompleteSnapshotError
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, GenerationConfig, LlamaConfig, LlamaForCausalLM

from gptqmodel.models import GPTQModel, auto, loader
from gptqmodel.quantization import AutoModuleDecoderConfig, EXL3Config, QuantizeConfig
from gptqmodel.utils import BACKEND, PROFILE
from gptqmodel.utils import model as model_utils
from gptqmodel.utils.hf import INTERNAL_HF_GGUF_FILE_KWARG
from gptqmodel.weight_loader.source import CheckpointSource


def _record_dense_placement(monkeypatch):
    """Stand-in for WeightLoader placement of a dense HF load.

    GPT-QModel never forwards ``device_map`` to transformers (any non-None map
    makes transformers require Accelerate). The HF call loads on CPU and
    ``_place_hf_loaded_model`` applies the requested placement afterwards; the
    fake models here are not ``nn.Module`` trees, so record the request.
    """

    placements = []

    def record(model, placement, *, devices=None, offload_dir=None):
        placements.append({"placement": placement, "devices": devices})
        return model

    monkeypatch.setattr(loader, "_place_hf_loaded_model", record)
    return placements


def _loaded_model_stub():
    """A loaded-model double: ``GPTQModel.load`` logs the KV-cache estimate."""

    return SimpleNamespace(log_budget=lambda: None)


def test_load_treats_missing_absolute_path_as_local(monkeypatch):
    model_path = "/monster/data/model/Qwen3.5-35B-A3B"
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = _loaded_model_stub()

    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "list_repo_files", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected remote lookup")))

    def fake_from_pretrained(cls, model_id_or_path, quantize_config, **kwargs):
        assert model_id_or_path == model_path
        assert quantize_config is None
        return sentinel

    def fake_from_quantized(cls, *args, **kwargs):
        raise AssertionError("unexpected quantized load")

    monkeypatch.setattr(GPTQModel, "from_pretrained", classmethod(fake_from_pretrained))
    monkeypatch.setattr(GPTQModel, "from_quantized", classmethod(fake_from_quantized))

    result = GPTQModel.load(model_path)

    assert result is sentinel


def test_get_model_local_path_skips_snapshot_download_for_absolute_path(monkeypatch):
    model_path = "/monster/data/model/Qwen3.5-35B-A3B"

    monkeypatch.setattr(
        loader,
        "snapshot_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected snapshot download")),
    )

    assert loader.get_model_local_path(model_path) == model_path


def _partial_offline_hub_cache(tmp_path, monkeypatch, *, with_config=True):
    """A filtered pre-download: full tree listing, only load inputs on disk.

    ``hf download --include/--exclude`` leaves READMEs, git metadata and the
    duplicate ``original/*`` weights out while the repo tree listing records
    them. The Hub cache layout is the one ``snapshot_download`` reads.
    """

    import huggingface_hub.constants as hf_constants

    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    repo_id = "acme/offline-partial"
    revision = "0123456789abcdef0123456789abcdef01234567"
    cache_dir = tmp_path / "hub"
    storage = cache_dir / f"models--{repo_id.replace('/', '--')}"
    snapshot = storage / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (storage / "refs").mkdir()
    (storage / "refs" / "main").write_text(revision, encoding="utf-8")

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    LlamaForCausalLM(config).save_pretrained(snapshot)

    files = {
        path.relative_to(snapshot).as_posix(): {
            "size": path.stat().st_size,
            "blob_id": f"{index:040x}",
        }
        for index, path in enumerate(sorted(p for p in snapshot.rglob("*") if p.is_file()))
    }
    files["README.md"] = {"size": 1, "blob_id": "f" * 40}
    files[".gitattributes"] = {"size": 1, "blob_id": "e" * 40}
    files["original/consolidated.00.pth"] = {"size": 1, "blob_id": "d" * 40}
    (storage / "trees").mkdir()
    (storage / "trees" / f"{revision}.json").write_text(
        json.dumps({"format_version": 1, "files": files}), encoding="utf-8"
    )

    if not with_config:
        (snapshot / "config.json").unlink()
    return repo_id, cache_dir, snapshot


def test_get_model_local_path_accepts_filtered_offline_snapshot(tmp_path, monkeypatch):
    """A partial cache transformers can load must also resolve here (#6172)."""

    repo_id, cache_dir, snapshot = _partial_offline_hub_cache(tmp_path, monkeypatch)

    # Transformers resolves the same filtered cache without the missing files.
    loaded = AutoModelForCausalLM.from_pretrained(
        repo_id,
        cache_dir=str(cache_dir),
        local_files_only=True,
    )
    assert loaded.config.model_type == "llama"

    # The Hub's own snapshot check rejects the cache; that is the old failure.
    with pytest.raises(IncompleteSnapshotError):
        snapshot_download(repo_id, cache_dir=str(cache_dir), local_files_only=True)

    assert loader.get_model_local_path(
        repo_id,
        cache_dir=str(cache_dir),
        local_files_only=True,
    ) == str(snapshot)


def test_get_model_local_path_rejects_offline_snapshot_without_config(tmp_path, monkeypatch):
    """A partial cache without the load entry point must still fail closed."""

    repo_id, cache_dir, snapshot = _partial_offline_hub_cache(
        tmp_path, monkeypatch, with_config=False
    )

    with pytest.raises(IncompleteSnapshotError):
        loader.get_model_local_path(
            repo_id,
            cache_dir=str(cache_dir),
            local_files_only=True,
        )

    assert not (snapshot / "config.json").exists()


def test_copy_py_files_uses_remote_metadata_downloads(monkeypatch, tmp_path):
    downloads = []

    monkeypatch.setattr(
        model_utils,
        "model_info",
        lambda *args, **kwargs: SimpleNamespace(
            siblings=[
                SimpleNamespace(rfilename="model.py"),
                SimpleNamespace(rfilename="README.md"),
                SimpleNamespace(rfilename="subdir/tokenizer.py"),
            ]
        ),
    )
    monkeypatch.setattr(
        model_utils,
        "hf_hub_download",
        lambda **kwargs: downloads.append(kwargs) or str(tmp_path / kwargs["filename"].replace("/", "_")),
    )

    model_utils.copy_py_files(str(tmp_path), model_id_or_path="org/repo")

    assert downloads == [
        {"repo_id": "org/repo", "filename": "model.py", "local_dir": str(tmp_path)},
        {"repo_id": "org/repo", "filename": "subdir/tokenizer.py", "local_dir": str(tmp_path)},
    ]


def test_get_model_files_size_uses_remote_metadata_sizes(monkeypatch):
    monkeypatch.setattr(
        model_utils,
        "model_info",
        lambda *args, **kwargs: SimpleNamespace(
            siblings=[
                SimpleNamespace(rfilename="model.safetensors", size=10),
                SimpleNamespace(rfilename="weights.bin", size=20),
                SimpleNamespace(rfilename="README.md", size=99),
                SimpleNamespace(rfilename="adapter.pt", size=None),
            ]
        ),
    )

    result = model_utils.get_model_files_size("org/repo")

    assert result == (30 / (1024 * 1024))


def test_gptqmodel_from_pretrained_forwards_dtype_kwarg(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}

    class FakeModelDefinition:
        @classmethod
        def from_pretrained(cls, pretrained_model_id_or_path, quantize_config, **kwargs):
            captured["path"] = pretrained_model_id_or_path
            captured["quantize_config"] = quantize_config
            captured["kwargs"] = kwargs
            return sentinel

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: FakeModelDefinition)

    result = GPTQModel.from_pretrained(
        "/tmp/fake-model",
        quantize_config=None,
        dtype=torch.float16,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["quantize_config"] is None
    assert captured["kwargs"]["dtype"] is torch.float16
    assert "torch_dtype" not in captured["kwargs"]


def test_gptqmodel_from_pretrained_forwards_backend_and_profile(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}

    class FakeModelDefinition:
        @classmethod
        def from_pretrained(cls, pretrained_model_id_or_path, quantize_config, **kwargs):
            captured["path"] = pretrained_model_id_or_path
            captured["quantize_config"] = quantize_config
            captured["kwargs"] = kwargs
            return sentinel

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: FakeModelDefinition)

    result = GPTQModel.from_pretrained(
        "/tmp/fake-model",
        quantize_config=None,
        backend="gguf_torch",
        profile=2,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["quantize_config"] is None
    assert captured["kwargs"]["backend"] == BACKEND.GGUF_TORCH
    assert captured["kwargs"]["profile"] == PROFILE.LOW_MEMORY


def test_gptqmodel_load_rejects_public_gguf_file_kwarg():
    with pytest.raises(TypeError, match="does not accept `gguf_file`"):
        GPTQModel.load("/tmp/fake-model", gguf_file="bonsai.gguf")


def test_gptqmodel_load_normalizes_direct_gguf_path_for_config_probe(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = _loaded_model_stub()
    config_calls = []
    captured = {}

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(auto, "isdir", lambda path: path == "/tmp/fake-model")
    monkeypatch.setattr(
        auto,
        "load_model_config",
        lambda *args, **kwargs: config_calls.append(kwargs) or fake_config,
    )
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(GPTQModel, "from_pretrained", classmethod(
        lambda cls, model_id_or_path, quantize_config, **kwargs: captured.update(
            {"path": model_id_or_path, "kwargs": kwargs}
        ) or sentinel
    ))
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected quantized load"))),
    )

    result = GPTQModel.load("/tmp/fake-model/bonsai.gguf")

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["kwargs"][INTERNAL_HF_GGUF_FILE_KWARG] == "bonsai.gguf"
    assert "gguf_file" not in captured["kwargs"]
    assert config_calls[0]["gguf_file"] == "bonsai.gguf"


def test_gptqmodel_load_forwards_backend_and_profile_to_from_pretrained(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = _loaded_model_stub()
    captured = {}

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "list_repo_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        GPTQModel,
        "from_pretrained",
        classmethod(
            lambda cls, model_id_or_path, quantize_config, **kwargs: captured.update(
                path=model_id_or_path,
                quantize_config=quantize_config,
                kwargs=kwargs,
            )
            or sentinel
        ),
    )
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected quantized load"))),
    )

    result = GPTQModel.load(
        "/tmp/fake-model",
        backend="gguf_torch",
        profile=PROFILE.LOW_MEMORY,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["quantize_config"] is None
    assert captured["kwargs"]["backend"] == BACKEND.GGUF_TORCH
    assert captured["kwargs"]["profile"] == PROFILE.LOW_MEMORY


def test_gptqmodel_load_treats_supported_floatx_checkpoint_as_source_with_auto_decoder(monkeypatch, tmp_path):
    model_dir = tmp_path / "native-floatx-source"
    model_dir.mkdir()
    fake_config = SimpleNamespace(quantization_config={"quant_method": "fp8", "fmt": "e4m3"})
    target_config = EXL3Config(
        bits=2.0,
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)],
    )
    sentinel = _loaded_model_stub()
    captured = {}

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(
        GPTQModel,
        "from_pretrained",
        classmethod(
            lambda cls, model_id_or_path, quantize_config, **kwargs: captured.update(
                path=model_id_or_path,
                quantize_config=quantize_config,
            )
            or sentinel
        ),
    )
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected inference load"))),
    )

    result = GPTQModel.load(str(model_dir), quantize_config=target_config)

    assert result is sentinel
    assert captured["path"] == str(model_dir)
    assert captured["quantize_config"] is target_config


def test_gptqmodel_from_pretrained_allows_supported_floatx_source_with_auto_decoder(monkeypatch):
    fake_config = SimpleNamespace(quantization_config={"quant_method": "fp8", "fmt": "e4m3"})
    target_config = EXL3Config(
        bits=2.0,
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)],
    )
    sentinel = SimpleNamespace(log_budget=lambda: None)

    class FakeModelDefinition:
        @classmethod
        def from_pretrained(cls, pretrained_model_id_or_path, quantize_config, **kwargs):
            assert pretrained_model_id_or_path == "native-floatx-source"
            assert quantize_config is target_config
            return sentinel

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: FakeModelDefinition)
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected inference load"))),
    )

    assert GPTQModel.from_pretrained("native-floatx-source", quantize_config=target_config) is sentinel


def test_gptqmodel_load_rejects_a_quantize_config_for_a_quantized_source(
    monkeypatch, tmp_path
):
    """A quantized source cannot take a different target config (#4945).

    ``load()`` used to route to ``from_quantized`` and drop the caller's
    config, so the checkpoint's own settings were used without a word.
    """
    model_dir = tmp_path / "gptq-source"
    model_dir.mkdir()
    fake_config = SimpleNamespace(quantization_config={"quant_method": "gptq"})
    target_config = EXL3Config(
        bits=2.0,
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)],
    )

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: True)
    monkeypatch.setattr(
        GPTQModel,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected source load"))),
    )
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected inference load"))),
    )

    with pytest.raises(ValueError, match="quantize_config.*quantized checkpoint"):
        GPTQModel.load(str(model_dir), quantize_config=target_config)


def test_gptqmodel_from_pretrained_routes_quantized_source_with_auto_decoder_to_from_quantized(
    monkeypatch,
):
    fake_config = SimpleNamespace(quantization_config={"quant_method": "gptq"})
    target_config = EXL3Config(
        bits=2.0,
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)],
    )
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(
        auto,
        "check_and_get_model_definition",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected source load")),
    )
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(
            lambda cls, model_id_or_path, **kwargs: captured.update(
                path=model_id_or_path,
                kwargs=kwargs,
            )
            or sentinel
        ),
    )

    result = GPTQModel.from_pretrained("gptq-source", quantize_config=target_config)

    assert result is sentinel
    assert captured["path"] == "gptq-source"
    assert captured["kwargs"]["trust_remote_code"] is False
    assert captured["kwargs"]["backend"] == BACKEND.AUTO
    assert captured["kwargs"]["device"] is None
    assert captured["kwargs"]["placement"] is None


def test_from_pretrained_redirect_preserves_explicit_load_options(monkeypatch):
    """Regression: redirecting a quantized checkpoint must not drop load options."""
    fake_config = SimpleNamespace(quantization_config={"quant_method": "gptq"})
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: True)
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(
            lambda cls, model_id_or_path, **kwargs: captured.update(
                path=model_id_or_path,
                kwargs=kwargs,
            )
            or sentinel
        ),
    )

    result = GPTQModel.from_pretrained(
        "quantized-checkpoint",
        quantize_config=None,
        backend=BACKEND.TORCH,
        device="cpu",
        placement="cpu",
        dtype=torch.float32,
        fuse=True,
        revision="abc123",
        tokenizer_trust_remote_code=True,
    )

    assert result is sentinel
    assert captured["path"] == "quantized-checkpoint"
    kwargs = captured["kwargs"]
    assert kwargs["backend"] == BACKEND.TORCH
    assert kwargs["device"] == "cpu"
    assert kwargs["placement"] == "cpu"
    assert kwargs["dtype"] == torch.float32
    assert kwargs["fuse"] is True
    assert kwargs["revision"] == "abc123"
    assert kwargs["tokenizer_trust_remote_code"] is True
    assert kwargs["trust_remote_code"] is False


def test_from_pretrained_redirect_rejects_inapplicable_profile(monkeypatch):
    fake_config = SimpleNamespace(quantization_config={"quant_method": "gptq"})

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: True)
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected quantized load"))),
    )

    with pytest.raises(ValueError, match="profile"):
        GPTQModel.from_pretrained(
            "quantized-checkpoint",
            quantize_config=None,
            profile=PROFILE.FAST,
        )


def test_gptqmodel_load_forwards_profile_without_explicit_backend(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = _loaded_model_stub()
    captured = {}

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "list_repo_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        GPTQModel,
        "from_pretrained",
        classmethod(
            lambda cls, model_id_or_path, quantize_config, **kwargs: captured.update(
                path=model_id_or_path,
                quantize_config=quantize_config,
                kwargs=kwargs,
            )
            or sentinel
        ),
    )
    monkeypatch.setattr(
        GPTQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected quantized load"))),
    )

    result = GPTQModel.load(
        "/tmp/fake-model",
        profile=PROFILE.LOW_MEMORY,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["quantize_config"] is None
    assert captured["kwargs"]["backend"] == BACKEND.AUTO
    assert captured["kwargs"]["profile"] == PROFILE.LOW_MEMORY


def test_gptqmodel_from_pretrained_normalizes_direct_gguf_path(monkeypatch):
    fake_config = SimpleNamespace(quantization_config=None)
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}
    config_calls = []

    class FakeModelDefinition:
        @classmethod
        def from_pretrained(cls, pretrained_model_id_or_path, quantize_config, **kwargs):
            captured["path"] = pretrained_model_id_or_path
            captured["kwargs"] = kwargs
            return sentinel

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(
        auto,
        "load_model_config",
        lambda *args, **kwargs: config_calls.append(kwargs) or fake_config,
    )
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda config: False)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: FakeModelDefinition)

    result = GPTQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert config_calls[0]["gguf_file"] == "bonsai.gguf"
    assert captured["kwargs"][INTERNAL_HF_GGUF_FILE_KWARG] == "bonsai.gguf"
    assert "gguf_file" not in captured["kwargs"]


def test_gptqmodel_from_quantized_forwards_dtype_kwarg(monkeypatch):
    sentinel = SimpleNamespace(log_budget=lambda: None)
    captured = {}

    class FakeModelDefinition:
        @classmethod
        def from_quantized(cls, model_id_or_path, **kwargs):
            captured["path"] = model_id_or_path
            captured["kwargs"] = kwargs
            return sentinel

    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False, **kw: trust_remote_code)
    monkeypatch.setattr(auto, "normalize_adapter", lambda adapter: adapter)
    monkeypatch.setattr(auto, "normalize_backend", lambda backend: backend)
    monkeypatch.setattr(auto, "check_and_get_model_definition", lambda *args, **kwargs: FakeModelDefinition)

    result = GPTQModel.from_quantized(
        "/tmp/fake-model",
        dtype=torch.bfloat16,
    )

    assert result is sentinel
    assert captured["path"] == "/tmp/fake-model"
    assert captured["kwargs"]["dtype"] is torch.bfloat16
    assert "torch_dtype" not in captured["kwargs"]


def test_model_loader_requires_lazy_turtle_for_offload_to_disk(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "llama"
            self.sub_configs = {}
            self.dtype = None

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config
            self.seqlen = None

        def eval(self):
            return self

    base_config = FakeConfig()
    shell_configs = []

    def fake_build_shell_model(_loader, config, **_kwargs):
        shell_configs.append(config)
        return FakeModel(config)

    def fake_convert_model(model, cleanup_original=False):
        assert cleanup_original is False
        model.config._experts_implementation = "linear_loop"
        return model

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(_path, config=None, **_kwargs):
            raise AssertionError("legacy eager turtle load should not run")

    @loader.ModelLoader
    class DummyQModel:
        loader = FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        @staticmethod
        def resolve_hf_conversion_map_reversed(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.checkpoint_source = kwargs.get("checkpoint_source")
            self.config = model.config

    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.float16)
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "load_model_config", lambda *_args, **_kwargs: base_config)
    monkeypatch.setattr(loader, "load_hf_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("gptqmodel.utils.hf.build_shell_model", fake_build_shell_model)
    monkeypatch.setattr(loader.defuser, "convert_model", fake_convert_model)
    monkeypatch.setattr(loader.CheckpointSource, "from_checkpoint", classmethod(lambda cls, **_kwargs: None))

    with pytest.raises(RuntimeError, match="can't open model path"):
        DummyQModel.from_pretrained(
            "/tmp/fake-model",
            quantize_config=QuantizeConfig(offload_to_disk=True),
            trust_remote_code=False,
        )

    assert shell_configs
    assert shell_configs[0] is not base_config
    assert shell_configs[0]._experts_implementation == "linear_loop"


def test_model_loader_uses_lazy_turtle_for_local_safetensors(monkeypatch, tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    shard_name = "model.safetensors"
    tensors = {
        "model.layers.0.linear.weight": torch.arange(16, dtype=torch.float16).view(4, 4),
    }
    save_file(tensors, str(model_dir / shard_name))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard_name)})
    )

    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "llama"
            self.sub_configs = {}
            self.dtype = None

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config
            self.seqlen = None

        def eval(self):
            return self

    base_config = FakeConfig()
    shell_configs = []
    load_calls = []

    def fake_build_shell_model(_loader, config, **_kwargs):
        shell_configs.append(config)
        return FakeModel(config)

    def fake_convert_model(model, cleanup_original=False):
        assert cleanup_original is False
        model.config._experts_implementation = "linear_loop"
        return model

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(_path, config=None, **_kwargs):
            load_calls.append(config)
            return FakeModel(config)

    @loader.ModelLoader
    class DummyQModel:
        loader = FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        HF_CONVERSION_MAP_REVERSED = (
            SimpleNamespace(source_patterns=["shell_model"], target_patterns=["model"]),
        )
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        @classmethod
        def resolve_hf_conversion_map_reversed(cls, *_args, **_kwargs):
            return copy.deepcopy(cls.HF_CONVERSION_MAP_REVERSED)

        def __init__(self, model, **kwargs):
            self.model = model
            self.checkpoint_source = kwargs.get("checkpoint_source")
            self.config = model.config

    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: str(model_dir))
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.float16)
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "load_model_config", lambda *_args, **_kwargs: base_config)
    monkeypatch.setattr(loader, "load_hf_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("gptqmodel.utils.hf.build_shell_model", fake_build_shell_model)
    monkeypatch.setattr(loader.defuser, "convert_model", fake_convert_model)

    instance = DummyQModel.from_pretrained(
        str(model_dir),
        quantize_config=QuantizeConfig(offload_to_disk=True),
        trust_remote_code=False,
    )

    assert shell_configs
    assert load_calls == []
    assert isinstance(instance.checkpoint_source, CheckpointSource)
    assert [
        (entry.source_patterns[0], entry.target_patterns[0])
        for entry in instance.checkpoint_source.translator._runtime_to_checkpoint_renamings
    ] == [
        (entry.source_patterns[0], entry.target_patterns[0])
        for entry in DummyQModel.HF_CONVERSION_MAP_REVERSED
    ]
    assert instance.checkpoint_source.config._experts_implementation == "linear_loop"
    assert instance.checkpoint_source.config is not instance.model.config


def test_model_loader_from_pretrained_forwards_dtype_kwarg(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "llama"
            self.sub_configs = {}
            self.dtype = None

    class FakeModel:
        def __init__(self, config):
            self.config = config

        def eval(self):
            return self

    load_calls = []

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(_path, config=None, **kwargs):
            load_calls.append(kwargs)
            return FakeModel(config)

    @loader.ModelLoader
    class DummyQModel:
        loader = FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config
            self.quantized = kwargs.get("quantized")

    placements = _record_dense_placement(monkeypatch)
    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "load_model_config", lambda *_args, **_kwargs: FakeConfig())
    monkeypatch.setattr(loader, "load_hf_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)

    instance = DummyQModel.from_pretrained(
        "/tmp/fake-model",
        quantize_config=None,
        dtype=torch.float16,
    )

    assert instance.quantized is False
    assert len(load_calls) == 1
    assert load_calls[0]["dtype"] is torch.float16
    assert "torch_dtype" not in load_calls[0]
    # Placement is GPT-QModel's job: transformers never receives a device_map.
    assert "device_map" not in load_calls[0]
    from gptqmodel.weight_loader import Placement

    # No device and no placement: the dense load binds ``accel:auto``.
    assert placements == [{"placement": Placement.single("accel:auto"), "devices": None}]


def test_model_loader_from_pretrained_normalizes_direct_gguf_path(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "llama"
            self.sub_configs = {}
            self.dtype = None

    class FakeModel:
        def __init__(self, config):
            self.config = config

        def eval(self):
            return self

    config_calls = []
    model_calls = []
    tokenizer_calls = []

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(path, config=None, **kwargs):
            model_calls.append({"path": path, "kwargs": kwargs})
            return FakeModel(config)

    @loader.ModelLoader
    class DummyQModel:
        loader = FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config
            self.quantized = kwargs.get("quantized")

    _record_dense_placement(monkeypatch)
    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.float16)
    monkeypatch.setattr(
        loader,
        "load_model_config",
        lambda *_args, **kwargs: config_calls.append(kwargs) or FakeConfig(),
    )
    monkeypatch.setattr(
        loader,
        "load_hf_tokenizer",
        lambda *_args, **kwargs: tokenizer_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)

    DummyQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
    )

    assert config_calls[0]["gguf_file"] == "bonsai.gguf"
    assert tokenizer_calls[0]["gguf_file"] == "bonsai.gguf"
    assert model_calls[0]["path"] == "/tmp/fake-model"
    assert model_calls[0]["kwargs"]["gguf_file"] == "bonsai.gguf"


@pytest.mark.parametrize("profile", [PROFILE.AUTO, PROFILE.FAST])
def test_model_loader_from_pretrained_native_bonsai_fast_profiles_use_dense_path(monkeypatch, profile):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "qwen3"
            self.sub_configs = {}
            self.dtype = None

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config

        def eval(self):
            return self

    config_calls = []
    tokenizer_calls = []
    model_calls = []
    auto_dtype_calls = []
    native_spec = loader.internal_gguf.GGUFQuantizedCheckpointSpec(
        model_type="qwen3",
        bits_alias="q1_0_g128",
        tensor_qtype=loader.internal_gguf.GGMLQuantizationType.Q1_0_g128,
        lm_head_quantized=True,
    )

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    @loader.ModelLoader
    class DummyQModel:
        loader = None
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config
            self.quantized = kwargs.get("quantized")

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(path, config=None, **kwargs):
            model_calls.append({"path": path, "kwargs": kwargs})
            return FakeModel(config)

    DummyQModel.loader = FakeInnerLoader

    _record_dense_placement(monkeypatch)
    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(
        loader,
        "auto_dtype",
        lambda *args, **kwargs: auto_dtype_calls.append(kwargs) or torch.bfloat16,
    )
    monkeypatch.setattr(
        loader,
        "load_model_config",
        lambda *_args, **kwargs: config_calls.append(kwargs) or FakeConfig(),
    )
    monkeypatch.setattr(
        loader,
        "load_hf_tokenizer",
        lambda *_args, **kwargs: tokenizer_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loader,
        "_resolve_native_quantized_gguf_checkpoint",
        lambda *_args, **_kwargs: ("/tmp/fake-model/bonsai.gguf", native_spec),
    )
    monkeypatch.setattr(
        DummyQModel,
        "from_quantized",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected low-memory redirect"))),
    )

    result = DummyQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
        profile=profile,
    )

    assert result.quantized is False
    assert config_calls[0]["gguf_file"] == "bonsai.gguf"
    assert tokenizer_calls[0]["gguf_file"] == "bonsai.gguf"
    assert auto_dtype_calls[0]["quant_inference"] is False
    assert model_calls[0]["path"] == "/tmp/fake-model"
    assert model_calls[0]["kwargs"]["gguf_file"] == "bonsai.gguf"
    assert model_calls[0]["kwargs"]["dtype"] is torch.bfloat16
    assert result.config.dtype is torch.bfloat16


def test_model_loader_from_pretrained_native_bonsai_fast_auto_enables_fa2_on_cuda(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "qwen3"
            self.sub_configs = {}
            self.dtype = None
            self.architectures = ["FakeModelForCausalLM"]

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config
            self.generation_config = GenerationConfig()

        def eval(self):
            return self

    model_calls = []
    native_spec = loader.internal_gguf.GGUFQuantizedCheckpointSpec(
        model_type="qwen3",
        bits_alias="q1_0_g128",
        tensor_qtype=loader.internal_gguf.GGMLQuantizationType.Q1_0_g128,
        lm_head_quantized=True,
    )

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    @loader.ModelLoader
    class DummyQModel:
        loader = None
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config
            self.quantized = kwargs.get("quantized")

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(path, config=None, **kwargs):
            if "attn_implementation" in kwargs:
                config._attn_implementation = kwargs["attn_implementation"]
            model_calls.append({"path": path, "kwargs": kwargs})
            return FakeModel(config)

    DummyQModel.loader = FakeInnerLoader

    _record_dense_placement(monkeypatch)
    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cuda"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.bfloat16)
    monkeypatch.setattr(loader, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(
        loader,
        "load_model_config",
        lambda *_args, **_kwargs: FakeConfig(),
    )
    monkeypatch.setattr(
        loader,
        "load_hf_tokenizer",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loader,
        "_resolve_native_quantized_gguf_checkpoint",
        lambda *_args, **_kwargs: ("/tmp/fake-model/bonsai.gguf", native_spec),
    )
    monkeypatch.setattr(
        loader,
        "_definition_model_class",
        lambda *_args, **_kwargs: type("FakeModelForCausalLM", (), {"_supports_flash_attn_2": True}),
    )

    DummyQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
        profile=PROFILE.FAST,
    )

    assert model_calls[0]["kwargs"]["attn_implementation"] == "flash_attention_2"


def test_model_loader_from_pretrained_native_bonsai_fast_keeps_explicit_attn_impl(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "qwen3"
            self.sub_configs = {}
            self.dtype = None
            self.architectures = ["FakeModelForCausalLM"]

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config
            self.generation_config = GenerationConfig()

        def eval(self):
            return self

    model_calls = []
    native_spec = loader.internal_gguf.GGUFQuantizedCheckpointSpec(
        model_type="qwen3",
        bits_alias="q1_0_g128",
        tensor_qtype=loader.internal_gguf.GGMLQuantizationType.Q1_0_g128,
        lm_head_quantized=True,
    )

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    @loader.ModelLoader
    class DummyQModel:
        loader = None
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config
            self.quantized = kwargs.get("quantized")

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(path, config=None, **kwargs):
            if "attn_implementation" in kwargs:
                config._attn_implementation = kwargs["attn_implementation"]
            model_calls.append({"path": path, "kwargs": kwargs})
            return FakeModel(config)

    DummyQModel.loader = FakeInnerLoader

    _record_dense_placement(monkeypatch)
    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cuda"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.bfloat16)
    monkeypatch.setattr(loader, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(
        loader,
        "load_model_config",
        lambda *_args, **_kwargs: FakeConfig(),
    )
    monkeypatch.setattr(
        loader,
        "load_hf_tokenizer",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loader,
        "_resolve_native_quantized_gguf_checkpoint",
        lambda *_args, **_kwargs: ("/tmp/fake-model/bonsai.gguf", native_spec),
    )
    monkeypatch.setattr(
        loader,
        "_definition_model_class",
        lambda *_args, **_kwargs: type("FakeModelForCausalLM", (), {"_supports_flash_attn_2": True}),
    )

    result = DummyQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
        profile=PROFILE.FAST,
        attn_implementation="sdpa",
    )

    assert model_calls[0]["kwargs"]["attn_implementation"] == "sdpa"
    assert getattr(result.model.config, "_gptqmodel_bonsai_dense_fast_cb", False) is False


@pytest.mark.parametrize(
    ("extra_kwargs", "expected_backend"),
    [
        ({"profile": PROFILE.LOW_MEMORY}, BACKEND.AUTO),
        ({"backend": BACKEND.GGUF_TORCH, "profile": PROFILE.LOW_MEMORY}, BACKEND.GGUF_TORCH),
    ],
)
def test_model_loader_from_pretrained_native_bonsai_low_memory_redirects_with_backend(monkeypatch, extra_kwargs, expected_backend):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "qwen3"
            self.sub_configs = {}
            self.dtype = None

    config_calls = []
    tokenizer_calls = []
    captured = {}
    sentinel = SimpleNamespace(log_budget=lambda: None)
    native_spec = loader.internal_gguf.GGUFQuantizedCheckpointSpec(
        model_type="qwen3",
        bits_alias="q1_0_g128",
        tensor_qtype=loader.internal_gguf.GGMLQuantizationType.Q1_0_g128,
        lm_head_quantized=True,
    )

    def fake_normalize(model_id_or_path, kwargs, *, api_name):
        assert model_id_or_path in {"/tmp/fake-model/bonsai.gguf", "/tmp/fake-model"}
        kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = "bonsai.gguf"
        return "/tmp/fake-model"

    @loader.ModelLoader
    class DummyQModel:
        loader = object()
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "normalize_model_id_or_path_for_hf_gguf", fake_normalize)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.bfloat16)
    monkeypatch.setattr(
        loader,
        "load_model_config",
        lambda *_args, **kwargs: config_calls.append(kwargs) or FakeConfig(),
    )
    monkeypatch.setattr(
        loader,
        "load_hf_tokenizer",
        lambda *_args, **kwargs: tokenizer_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader.defuser, "replace_fused_blocks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loader,
        "_resolve_native_quantized_gguf_checkpoint",
        lambda *_args, **_kwargs: ("/tmp/fake-model/bonsai.gguf", native_spec),
    )
    monkeypatch.setattr(
        DummyQModel,
        "from_quantized",
        classmethod(lambda cls, model_id_or_path, **kwargs: captured.update(path=model_id_or_path, kwargs=kwargs) or sentinel),
    )

    result = DummyQModel.from_pretrained(
        "/tmp/fake-model/bonsai.gguf",
        quantize_config=None,
        **extra_kwargs,
    )

    assert result is sentinel
    assert config_calls[0]["gguf_file"] == "bonsai.gguf"
    assert tokenizer_calls[0]["gguf_file"] == "bonsai.gguf"
    assert captured["path"] == "/tmp/fake-model"
    assert captured["kwargs"][INTERNAL_HF_GGUF_FILE_KWARG] == "bonsai.gguf"
    assert captured["kwargs"]["backend"] == expected_backend
    assert captured["kwargs"]["dtype"] is torch.bfloat16


def test_model_loader_falls_back_when_meta_shell_build_hits_meta_tensor_item(monkeypatch):
    class FakeConfig:
        def __init__(self):
            self._experts_implementation = None
            self.model_type = "llama"
            self.sub_configs = {}
            self.dtype = None

        def to_dict(self):
            return {"max_position_embeddings": 128}

    class FakeModel:
        def __init__(self, config):
            self.config = config
            self.seqlen = None

        def eval(self):
            return self

    base_config = FakeConfig()
    load_calls = []

    def fake_build_shell_model(_loader, config, **_kwargs):
        raise RuntimeError("Tensor.item() cannot be called on meta tensors")

    def fake_convert_model(model, cleanup_original=False):
        assert cleanup_original is False
        model.config._experts_implementation = "linear_loop"
        return model

    class FakeInnerLoader:
        @staticmethod
        def from_pretrained(_path, config=None, **kwargs):
            load_calls.append(kwargs)
            return FakeModel(config)

    @loader.ModelLoader
    class DummyQModel:
        loader = FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        # BaseQModel's default; the double must not lose the text path.
        require_load_tokenizer = True
        supports_desc_act = [True, False]
        config_class = None

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.checkpoint_source = kwargs.get("checkpoint_source")
            self.quantize_config = kwargs.get("quantize_config")
            self.config = model.config

    monkeypatch.setattr(loader, "check_versions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_args, **_kwargs: "/tmp/fake-model")
    monkeypatch.setattr(loader, "auto_select_device", lambda *_args, **_kwargs: torch.device("cpu"))
    monkeypatch.setattr(loader, "auto_dtype", lambda *_args, **_kwargs: torch.float16)
    monkeypatch.setattr(loader, "print_module_tree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "load_model_config", lambda *_args, **_kwargs: base_config)
    monkeypatch.setattr(loader, "load_hf_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("gptqmodel.utils.hf.build_shell_model", fake_build_shell_model)
    monkeypatch.setattr(loader.defuser, "convert_model", fake_convert_model)

    instance = DummyQModel.from_pretrained(
        "/tmp/fake-model",
        quantize_config=QuantizeConfig(offload_to_disk=True),
        trust_remote_code=False,
    )

    assert len(load_calls) == 1
    assert "device_map" not in load_calls[0]
    assert load_calls[0]["low_cpu_mem_usage"] is False
    assert instance.checkpoint_source is None
    assert instance.quantize_config.offload_to_disk is True
    assert instance.model.config._experts_implementation == "linear_loop"
    assert instance.model.config is not base_config
