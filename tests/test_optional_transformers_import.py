# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package imports and exposes basic APIs without Transformers installed."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


REPO = Path(__file__).resolve().parents[1]


def _write_package_owned_config(path: Path) -> Path:
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "brumby",
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "chunk_size": 3,
            }
        )
    )
    return path


def _run(program: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program), *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _write_tokenizer_checkpoint(
    path: Path,
    *,
    model_type: str = "qwen2",
    tokenizer_class: str | None = "Qwen2Tokenizer",
    with_config: bool = True,
) -> Path:
    path.mkdir(parents=True)
    if with_config:
        (path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": model_type,
                    "vocab_size": 8,
                    "hidden_size": 8,
                    "intermediate_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                }
            ),
            encoding="utf-8",
        )
    tokenizer_config = {"pad_token": "<pad>"}
    if tokenizer_class is not None:
        tokenizer_config["tokenizer_class"] = tokenizer_class
    (path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "[UNK]": 3, "a": 4, "b": 5, "ab": 6}
    backend = Tokenizer(models.BPE(vocab, [("a", "b")], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path / "tokenizer.json"))
    return path


def test_gptqmodel_imports_without_transformers():
    result = _run(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import gptqmodel
        from gptqmodel import BaseQuantizeConfig, GPTQConfig, GPTQModel
        from gptqmodel._accelerate_isolation import is_installed
        from gptqmodel.models.ports.runtime import (
            ContinuousBatchingConfig,
            PreTrainedTokenizerBase,
            PythonBackend,
            TokenizersBackend,
        )

        assert not is_installed()
        assert GPTQConfig(bits=4, group_size=128).bits == 4
        assert BaseQuantizeConfig is not None and GPTQModel is not None
        assert issubclass(PythonBackend, PreTrainedTokenizerBase)
        assert issubclass(TokenizersBackend, PreTrainedTokenizerBase)
        assert ContinuousBatchingConfig is not None
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_runtime_modules_import_without_transformers():
    result = _run(
        """
        import importlib.abc
        import importlib
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import gptqmodel
        from gptqmodel import GPTQModel

        modules = (
            "gptqmodel.models.ports.runtime.configuration",
            "gptqmodel.models.ports.runtime.generation",
            "gptqmodel.models.ports.runtime.tokenization",
            "gptqmodel.models.ports.runtime.cache",
            "gptqmodel_torch.defusing",
            "gptqmodel_torch.tokenization",
        )
        for name in modules:
            module = importlib.import_module(name)
            assert module.__name__ == name

        assert gptqmodel is not None
        assert GPTQModel is not None
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("RUNTIME_MODULES_WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert (
        result.returncode == 0
        and "RUNTIME_MODULES_WITHOUT_TRANSFORMERS_OK" in result.stdout
    ), (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_runtime_cache_processor_and_tokenizer_work_without_transformers(tmp_path):
    result = _run(
        """
        import importlib.abc
        import sys
        from pathlib import Path

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from tokenizers import Tokenizer, models

        from gptqmodel.models.ports.runtime import (
            ImageProcessingMixin,
            ProcessorMixin,
            TokenizersBackend,
            cache,
            is_processor,
        )

        dynamic = cache.DynamicCache()
        key = torch.randn(1, 2, 2, 4)
        value = torch.randn(1, 2, 2, 4)
        dynamic.update(key, value, 0)
        assert dynamic.get_seq_length() == 2
        assert isinstance(dynamic, cache.Cache)

        class TinyImageProcessor(ImageProcessingMixin):
            model_input_names = ["pixel_values"]

        class TinyProcessor(ProcessorMixin):
            def __init__(self, image_processor=None, chat_template=None):
                super().__init__(image_processor, chat_template=chat_template)

        processor = TinyProcessor(
            TinyImageProcessor(size={"height": 8, "width": 8}),
            chat_template="{{ messages[0]['content'] }}",
        )
        assert is_processor(processor)
        processor.save_pretrained(sys.argv[1])
        assert (Path(sys.argv[1]) / "processor_config.json").is_file()
        restored = TinyProcessor.from_pretrained(
            sys.argv[1],
            image_processor=processor.image_processor,
        )
        assert restored.chat_template == "{{ messages[0]['content'] }}"

        tokenizer = TokenizersBackend(
            tokenizer_object=Tokenizer(models.WordLevel({"a": 0}, unk_token="a")),
            unk_token="a",
        )
        assert tokenizer("a")["input_ids"] == [0]
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("RUNTIME_COMPAT_WITHOUT_TRANSFORMERS_OK")
        """,
        str(tmp_path),
    )
    assert (
        result.returncode == 0
        and "RUNTIME_COMPAT_WITHOUT_TRANSFORMERS_OK" in result.stdout
    ), (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_accelerate_isolation_requires_explicit_opt_in():
    result = _run(
        """
        import gptqmodel
        import transformers
        import transformers.utils as tf_utils
        from gptqmodel import hf_compat
        from gptqmodel import _accelerate_isolation as isolation

        assert not isolation.is_installed()
        hf_compat.enable(transformers)
        assert isolation.is_installed()
        assert tf_utils.is_accelerate_available.__module__ == "gptqmodel._accelerate_isolation"

        hf_compat.enable(transformers)  # idempotent
        assert isolation.is_installed()
        with isolation.isolated():
            assert isolation.is_isolated()
        print("ISOLATION_INSTALLED_OK")
        """
    )
    assert result.returncode == 0 and "ISOLATION_INSTALLED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_native_transformers_probes_degrade_without_transformers(tmp_path):
    checkpoint = _write_package_owned_config(tmp_path / "brumby")
    result = _run(
        f"""
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.local import local_model_loader
        from gptqmodel.utils import hf

        assert hf.is_package_native_config_type("llama") is True
        assert hf.is_package_native_config_type("minicpmv") is False
        assert hf._detect_native_model_port_causallm_support({str(checkpoint)!r}) == (
            False,
            "brumby",
            None,
        )
        assert hf.has_native_model_port_causallm_support({str(checkpoint)!r}) is False
        assert hf.has_native_model_port_support(
            {str(checkpoint)!r}, local_model_loader("brumby")
        ) is True
        assert hf.has_native_model_port_support({str(checkpoint)!r}, object()) is False
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("PROBES_DEGRADED_OK")
        """
    )
    assert result.returncode == 0 and "PROBES_DEGRADED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_owned_config_loads_without_transformers(tmp_path):
    checkpoint = _write_package_owned_config(tmp_path / "brumby")
    result = _run(
        f"""
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.utils.hf import load_model_config, resolve_trust_remote_code

        assert resolve_trust_remote_code({str(checkpoint)!r}, trust_remote_code=True) is False
        config = load_model_config({str(checkpoint)!r})
        assert type(config).__name__ == "BrumbyConfig"
        assert config.model_type == "brumby"
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("PACKAGE_CONFIG_LOADED_OK")
        """
    )
    assert result.returncode == 0 and "PACKAGE_CONFIG_LOADED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_model_dequant_imports_and_uses_local_loader_without_transformers():
    result = _run(
        """
        import importlib.abc
        import sys
        import types
        from contextlib import nullcontext
        from types import SimpleNamespace

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        def module(name, **attrs):
            mod = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(mod, key, value)
            sys.modules[name] = mod
            return mod

        class BaseCompressor:
            pass

        class QuantizationConfig:
            pass

        class QuantizationScheme:
            pass

        module("compressed_tensors")
        module("compressed_tensors.compressors")
        module("compressed_tensors.compressors.base", BaseCompressor=BaseCompressor)
        module("compressed_tensors.compressors.model_compressors")
        module(
            "compressed_tensors.compressors.model_compressors.model_compressor",
            map_module_to_scheme=lambda model: {},
        )
        module(
            "compressed_tensors.quantization",
            QuantizationConfig=QuantizationConfig,
            QuantizationScheme=QuantizationScheme,
        )
        module("compressed_tensors.quantization.quant_scheme", QuantizationScheme=QuantizationScheme)
        module("compressed_tensors.quantization.lifecycle")
        module(
            "compressed_tensors.quantization.lifecycle.apply",
            apply_quantization_config=lambda *a, **k: None,
        )

        from gptqmodel.utils import model_dequant
        from gptqmodel.models import local as local_module
        from gptqmodel.utils import hf as hf_module

        deps = model_dequant._get_compressed_tensors_dependencies()
        assert "AutoModelForCausalLM" not in deps
        assert "AutoModel" not in deps
        assert "transformers" not in sys.modules

        import torch

        seen = []

        class FakeLocalLoader:
            def from_config(self, config, **kwargs):
                seen.append("local")
                return torch.nn.Linear(2, 2)

        local_module.local_model_loader = lambda model_type: (
            FakeLocalLoader() if model_type == "supported_model" else None
        )
        hf_module.load_model_config = lambda path, **kwargs: SimpleNamespace(
            model_type="supported_model",
            to_dict=lambda: {"model_type": "supported_model"},
        )
        hf_module.resolve_trust_remote_code = lambda path, **kwargs: False

        runtime_deps = {
            "init_empty_weights": lambda **kwargs: nullcontext(),
            "apply_quantization_config": lambda *a, **k: None,
            "map_module_to_scheme": lambda model: {"m": 1},
        }
        schemes = model_dequant._discover_compressed_tensors_module_schemes(
            "fake", SimpleNamespace(), deps=runtime_deps
        )
        assert schemes == {"m": 1}
        assert seen == ["local"]

        # Unsupported model types need Transformers and fail with a clear message.
        local_module.local_model_loader = lambda model_type: None
        try:
            model_dequant._discover_compressed_tensors_module_schemes(
                "fake", SimpleNamespace(), deps=runtime_deps
            )
        except RuntimeError as exc:
            assert "no package-owned model port" in str(exc), str(exc)
        else:
            raise AssertionError("expected a RuntimeError for an unsupported model type")

        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("MODEL_DEQUANT_WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert result.returncode == 0 and "MODEL_DEQUANT_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def _write_tiny_package_checkpoint(root, *, model_type="llama"):
    import json

    import torch
    from safetensors.torch import save_file

    if model_type == "llama":
        from gptqmodel.models.ports.native.llama import configuration_llama, modeling_llama

        torch.manual_seed(0)
        config = configuration_llama.LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            rms_norm_eps=1e-5,
            tie_word_embeddings=False,
        )
        model = modeling_llama.LlamaForCausalLM(config)
        payload = config.to_dict()
        payload["architectures"] = ["LlamaForCausalLM"]
    else:
        model = None
        payload = {
            "model_type": model_type,
            "hidden_size": 16,
            "vocab_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        }

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    if model is not None:
        save_file(
            {name: value.contiguous() for name, value in model.state_dict().items()},
            str(root / "model.safetensors"),
        )
    return root


def test_base_model_teacher_and_reference_load_without_transformers(tmp_path):
    checkpoint = _write_tiny_package_checkpoint(tmp_path / "tiny-llama")
    result = _run(
        f"""
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel.models.base import BaseQModel, _load_norm_teacher

        teacher = _load_norm_teacher(
            {str(checkpoint)!r}, dtype=torch.float32, trust_remote_code=False
        )
        assert type(teacher).__module__.startswith("gptqmodel.")
        assert sum(parameter.numel() for parameter in teacher.parameters()) > 0

        owner = SimpleNamespace(model=torch.nn.Linear(2, 2))
        reference = BaseQModel._measurement_reference(
            owner, SimpleNamespace(reference={str(checkpoint)!r}, device="cpu")
        )
        assert type(reference).__module__.startswith("gptqmodel.")
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("BASE_MODEL_WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert result.returncode == 0 and "BASE_MODEL_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_base_model_teacher_and_reference_report_missing_transformers(tmp_path):
    checkpoint = _write_tiny_package_checkpoint(tmp_path / "unknown", model_type="unknown_model_xyz")
    result = _run(
        f"""
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel.models.base import BaseQModel, _load_norm_teacher

        for label, call in (
            (
                "teacher",
                lambda: _load_norm_teacher(
                    {str(checkpoint)!r}, dtype=torch.float32, trust_remote_code=False
                ),
            ),
            (
                "reference",
                lambda: BaseQModel._measurement_reference(
                    SimpleNamespace(model=torch.nn.Linear(2, 2)),
                    SimpleNamespace(reference={str(checkpoint)!r}, device="cpu"),
                ),
            ),
        ):
            try:
                call()
            except ImportError as exc:
                assert "no package-owned model port" in str(exc), (label, str(exc))
            else:
                raise AssertionError(f"{{label}} should require Transformers")
        print("BASE_MODEL_UNSUPPORTED_WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert result.returncode == 0 and "BASE_MODEL_UNSUPPORTED_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_tokenizer_loads_without_transformers(tmp_path):
    qwen_path = _write_tokenizer_checkpoint(tmp_path / "qwen2")
    tokenizer_only_path = _write_tokenizer_checkpoint(
        tmp_path / "tokenizer-only",
        with_config=False,
        tokenizer_class=None,
    )
    unported_path = _write_tokenizer_checkpoint(
        tmp_path / "unported",
        model_type="bert",
        tokenizer_class="UnportedTokenizer",
    )

    result = _run(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        qwen_path, tokenizer_only_path, unported_path = sys.argv[1:4]

        from gptqmodel.models.ports.native.auto import NativeTokenizer
        from gptqmodel.utils.hf import (
            load_explicit_tokenizer,
            load_hf_tokenizer,
            load_model_config,
            resolve_trust_remote_code,
        )
        from gptqmodel_torch.tokenization._framework import AutoConfig, AutoTokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

        assert tokenizer_class_from_name("Qwen2Tokenizer") is not None
        assert tokenizer_class_from_name("FNetTokenizer") is not None
        assert tokenizer_class_from_name("UnportedTokenizer") is None
        assert tokenizer_class_from_name("MissingTokenizer") is None

        for load in (
            lambda: NativeTokenizer.from_pretrained(qwen_path),
            lambda: AutoTokenizer.from_pretrained(qwen_path),
            lambda: load_hf_tokenizer(qwen_path),
        ):
            tokenizer = load()
            assert tokenizer("a b")["input_ids"] == [4, 5], (type(tokenizer), tokenizer("a b"))

        config = load_model_config(qwen_path)
        assert config.model_type == "qwen2"
        assert AutoConfig.from_pretrained(qwen_path).model_type == "qwen2"
        assert resolve_trust_remote_code(qwen_path, trust_remote_code=True) is False

        tokenizer = load_hf_tokenizer(qwen_path, model_config=config, trust_remote_code=True)
        assert tokenizer("a b")["input_ids"] == [4, 5]
        wrapped = load_explicit_tokenizer(tokenizer, model_config=config)
        assert wrapped("a b")["input_ids"] == [4, 5]

        tokenizer = load_hf_tokenizer(tokenizer_only_path)
        assert tokenizer("a b")["input_ids"]

        try:
            AutoTokenizer.from_pretrained(unported_path)
        except ValueError as exc:
            message = str(exc)
            assert "not package-owned" in message, message
            assert "trust_remote_code" in message, message
            assert "get_class_from_dynamic_module" in message, message
        else:
            raise AssertionError("unported tokenizer class unexpectedly loaded")

        for kwargs, option in (
            ({"tokenizer_type": "bert"}, "tokenizer_type"),
            ({"mistral_format": "tekken"}, "mistral_format"),
        ):
            try:
                AutoTokenizer.from_pretrained(qwen_path, **kwargs)
            except ValueError as exc:
                assert option in str(exc), str(exc)
            else:
                raise AssertionError(f"{option} unexpectedly loaded")

        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("TOKENIZER_WITHOUT_TRANSFORMERS_OK")
        """,
        str(qwen_path),
        str(tokenizer_only_path),
        str(unported_path),
    )
    assert result.returncode == 0 and "TOKENIZER_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_unsupported_config_requires_package_port_with_clear_error(tmp_path):
    checkpoint = tmp_path / "unsupported"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "unported_fixture"}))
    result = _run(
        f"""
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.utils.hf import load_model_config

        try:
            load_model_config({str(checkpoint)!r})
        except ImportError as exc:
            message = str(exc)
            assert "no package-owned model port" in message, message
            assert "unported_fixture" in message, message
        else:
            raise AssertionError("expected a missing-package-port ImportError")
        print("UNSUPPORTED_CONFIG_ERROR_OK")
        """
    )
    assert result.returncode == 0 and "UNSUPPORTED_CONFIG_ERROR_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_generation_config_autofix_without_transformers():
    result = _run(
        """
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.runtime import GenerationConfig
        from gptqmodel.utils import hf

        class SpecializedGenerationConfig(GenerationConfig):
            pass

        config = GenerationConfig(max_new_tokens=4, do_sample=False)
        assert hf._is_standard_generation_config(config) is True
        model = SimpleNamespace(generation_config=config, can_generate=lambda: True)
        hf.autofix_hf_model_config(model)
        assert model.generation_config is config

        specialized = SpecializedGenerationConfig()
        assert hf._is_standard_generation_config(specialized) is False
        model = SimpleNamespace(generation_config=specialized, can_generate=lambda: True)
        hf.autofix_hf_model_config(model)
        assert model.generation_config is specialized
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("GENERATION_CONFIG_AUTOFIX_OK")
        """
    )
    assert result.returncode == 0 and "GENERATION_CONFIG_AUTOFIX_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


@pytest.mark.parametrize("blocked", [False, True], ids=["normal", "blocked"])
def test_package_owned_model_loads_and_quantizes_without_transformers(tmp_path, blocked):
    from tests.tiny_tokenizer import write_tiny_tokenizer

    checkpoint = _write_tiny_package_checkpoint(tmp_path / "tiny-llama")
    write_tiny_tokenizer(checkpoint, vocab_size=32)
    result = _run(
        f"""
        import importlib.abc
        import sys

        probes = []

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    probes.append(fullname)
                    if {blocked}:
                        raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel import BACKEND, CalibrationConfig, GPTQConfig, GPTQModel

        assert not probes, probes
        model = GPTQModel.load(
            {str(checkpoint)!r},
            backend=BACKEND.TORCH,
            dtype=torch.bfloat16,
            quantize_config=GPTQConfig(bits=4, group_size=16, sym=True, offload_to_disk=False, device="cpu"),
        )
        assert type(model.model).__module__.startswith("gptqmodel.")

        model.quantize(
            CalibrationConfig(
                dataset=[{{"input_ids": torch.arange(32).unsqueeze(0)}}],
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
        )
        assert model.quantized
        packed = {str(tmp_path / "packed")!r}
        model.save(packed)
        loaded = GPTQModel.load(packed, device="cpu", backend=BACKEND.TORCH, dtype=torch.bfloat16)
        assert loaded.quantized
        ids = torch.tensor([[1, 2, 3]])
        assert torch.isfinite(loaded.model(ids).logits).all()
        tokens = loaded.generate(input_ids=ids, max_new_tokens=2, do_sample=False)
        assert tokens.shape[1] > ids.shape[1]
        assert not probes, probes
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("PACKAGE_MODEL_QUANTIZED_OK")
        """
    )
    assert result.returncode == 0 and "PACKAGE_MODEL_QUANTIZED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_unsupported_model_and_processor_fail_without_importing_transformers():
    result = _run(
        """
        import importlib.abc
        import sys

        attempts = []

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    attempts.append(fullname)
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel.models.base import (
            AutoModelForCausalLM,
            AutoProcessor,
            BaseQModel,
            _is_model_object,
        )
        from gptqmodel.models.ports.runtime import PreTrainedModel

        class PackageModel(PreTrainedModel):
            pass

        package_model = object.__new__(PackageModel)
        assert _is_model_object(package_model) is True
        assert _is_model_object(torch.nn.Linear(2, 2)) is False

        class Unsupported(BaseQModel):
            pass

        owner = object.__new__(Unsupported)
        owner.model = None
        owner.tokenizer = None
        owner.trust_remote_code = False
        owner._processor_load_kwargs = {}

        attempts.clear()
        for label, call in (
            ("base loader", lambda: BaseQModel.loader.from_pretrained("unsupported")),
            ("auto model", lambda: AutoModelForCausalLM.from_pretrained("unsupported")),
            ("auto processor", lambda: AutoProcessor.from_pretrained("unsupported")),
            (
                "required processor",
                lambda: Unsupported._load_required_processor(owner, "unsupported"),
            ),
        ):
            try:
                call()
            except ImportError as exc:
                assert "no package-owned" in str(exc), (label, str(exc))
                assert "Transformers" in str(exc), (label, str(exc))
            else:
                raise AssertionError(f"{label} should reject an unsupported model type")
        assert not attempts, f"unsupported paths imported Transformers: {attempts}"
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("UNSUPPORTED_FALLBACKS_REJECTED_OK")
        """
    )
    assert result.returncode == 0 and "UNSUPPORTED_FALLBACKS_REJECTED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_tokenizers_accept_late_framework_base():
    result = _run(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        blocker = BlockTransformers()
        sys.meta_path.insert(0, blocker)

        from tokenizers import Tokenizer, models

        from gptqmodel.models.ports import runtime

        class SlowTokenizer(runtime.PythonBackend):
            def __init__(self):
                self._vocab = {"a": 0, "b": 1, "<unk>": 2, "<s>": 3, "</s>": 4}
                super().__init__(unk_token="<unk>", bos_token="<s>", eos_token="</s>")

            @property
            def vocab_size(self):
                return len(self._vocab)

            def get_vocab(self):
                return dict(self._vocab)

            def _tokenize(self, text):
                return list(text)

            def _convert_token_to_id(self, token):
                return self._vocab.get(token, 2)

            def _convert_id_to_token(self, index):
                return {value: key for key, value in self._vocab.items()}.get(index, "<unk>")

        fast = runtime.TokenizersBackend(
            tokenizer_object=Tokenizer(models.WordLevel({"a": 0}, unk_token="a")),
            unk_token="a",
        )
        slow = SlowTokenizer()
        assert "transformers" not in sys.modules

        sys.meta_path.remove(blocker)
        import transformers
        from transformers import PreTrainedTokenizerBase

        from gptqmodel import hf_compat

        assert not isinstance(fast, PreTrainedTokenizerBase)
        hf_compat.enable(transformers)
        assert isinstance(fast, PreTrainedTokenizerBase)
        assert isinstance(slow, PreTrainedTokenizerBase)
        assert issubclass(runtime.TokenizersBackend, PreTrainedTokenizerBase)
        assert issubclass(runtime.PythonBackend, PreTrainedTokenizerBase)
        assert fast.__class__ is type(fast)
        assert slow.__class__ is type(slow)
        assert runtime.PreTrainedTokenizerBase.__getattribute__ is object.__getattribute__
        print("LATE_FRAMEWORK_BASE_OK")
        """
    )
    assert result.returncode == 0 and "LATE_FRAMEWORK_BASE_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_scripts_import_without_transformers():
    result = _run(
        """
        import importlib.abc
        import importlib.util
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())
        sys.path.insert(0, "scripts")

        scripts = [
            "scripts/ab_schur_replay_nvfp4.py",
            "scripts/bench_thread_parallel_pack.py",
            "scripts/bench_thread_utilization.py",
            "scripts/benchmark_admmq_ppl.py",
            "scripts/benchmark_g2ptq_ppl.py",
            "scripts/benchmark_llama3_2_paged_attention.py",
            "scripts/benchmark_llama_cpp_vs_gptqmodel_gguf.py",
            "scripts/benchmark_nvfp4_arc_easy.py",
            "scripts/benchmark_nvfp4_ppl.py",
            "scripts/benchmark_quantization_quality_gate.py",
            "scripts/benchmark_qwen35_moe_ab.py",
            "scripts/benchmark_rdna4_quant.py",
            "scripts/benchmark_sealkv_attention.py",
            "scripts/benchmark_sealkv_codec.py",
            "scripts/benchmark_sealkv_long_context.py",
            "scripts/benchmark_sinq_decode.py",
            "scripts/benchmark_sinq_ppl.py",
            "scripts/benchmark_tetra_ppl.py",
            "scripts/benchmark_turboquant_kv.py",
            "scripts/benchmark_twla_ppl.py",
            "scripts/benchmark_vptq.py",
            "scripts/check_kv_cache_models.py",
            "scripts/evaluate_qwen35_moe_multimodal_calibration.py",
            "scripts/gil0_api_probe.py",
            "scripts/gsm8k_eval.py",
            "scripts/gsq_paper/build_corpus.py",
            "scripts/tt_llama_decode.py",
            "scripts/tt_quantization_perplexity.py",
            "scripts/tt_quantize_blockfloat.py",
        ]

        skipped = []
        for rel in scripts:
            name = "_script_probe_" + rel.replace("/", "_").replace(".", "_")
            spec = importlib.util.spec_from_file_location(name, rel)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except ModuleNotFoundError as exc:
                missing = exc.name or ""
                if missing.startswith("gptqmodel") or missing.startswith("transformers"):
                    raise
                skipped.append((rel, missing))
            finally:
                sys.modules.pop(name, None)

        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print(f"SCRIPTS_WITHOUT_TRANSFORMERS_OK skipped={len(skipped)}")
        """
    )
    assert result.returncode == 0 and "SCRIPTS_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_cache_rollback_contract_works_without_transformers():
    result = _run(
        """
        import importlib.abc
        import sys
        import types

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch

        from gptqmodel.models.ports.runtime import (
            DynamicCache,
            DynamicLayer,
            DynamicSlidingWindowLayer,
            StaticLayer,
            cache_layer_kind,
            cache_layers_restorable,
            is_exact_cache_class,
        )

        assert cache_layer_kind(DynamicLayer) == "dynamic"
        assert cache_layer_kind(DynamicLayer()) == "dynamic"
        assert cache_layer_kind(StaticLayer) == "static"
        assert cache_layer_kind(StaticLayer(max_cache_len=4)) == "static"
        assert cache_layer_kind(DynamicSlidingWindowLayer) == "dynamic_sliding_window"
        assert cache_layer_kind(type("CustomDynamicLayer", (DynamicLayer,), {})) is None
        assert is_exact_cache_class(DynamicCache(), DynamicCache)
        assert not is_exact_cache_class(type("CustomDynamicCache", (DynamicCache,), {})(), DynamicCache)
        lazy = DynamicCache()
        assert cache_layers_restorable(lazy, frozenset({"dynamic"}))
        assert not cache_layers_restorable(lazy, frozenset({"static"}))

        from gptqmodel.models.ports.exaone.configuration_exaone import ExaoneConfig
        from gptqmodel.models.ports.exaone.modeling_exaone import ExaoneForCausalLM

        exaone_config = ExaoneConfig(
            vocab_size=37, hidden_size=32, intermediate_size=48, num_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8,
            attn_implementation="eager", bos_token_id=1, eos_token_id=2, pad_token_id=0,
            tie_word_embeddings=False,
        )
        torch.manual_seed(112)
        exaone = ExaoneForCausalLM(exaone_config).eval()
        ids = torch.tensor([[1, 3, 7]])
        exaone_cache = DynamicCache()
        output = exaone(ids, cache=exaone_cache, use_cache=True)
        assert output.past_key_values is exaone_cache
        assert exaone_cache.get_seq_length() == 3

        from gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
        from gptqmodel.models.ports.deepseek_v2.modeling_deepseek_v2 import DeepseekV2ForCausalLM

        deepseek_config = DeepseekV2Config(
            vocab_size=43, hidden_size=24, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=8, q_lora_rank=8,
            qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=6, n_routed_experts=4,
            num_experts_per_tok=2, n_group=2, topk_group=1, moe_intermediate_size=12,
            n_shared_experts=2, first_k_dense_replace=1, max_position_embeddings=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, attention_dropout=0.0,
            experts_implementation="eager",
        )
        torch.manual_seed(271)
        deepseek = DeepseekV2ForCausalLM(deepseek_config).eval()
        deepseek_cache = DynamicCache()
        output = deepseek(ids, cache=deepseek_cache, use_cache=True)
        assert output.past_key_values is deepseek_cache
        assert deepseek_cache.get_seq_length() == 3

        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )

        # Framework classes resolve lazily from an already-loaded module without importing Transformers.
        module = types.ModuleType("transformers.cache_utils")

        class DynamicLayer:
            pass

        module.DynamicLayer = DynamicLayer
        sys.modules["transformers.cache_utils"] = module
        assert cache_layer_kind(DynamicLayer) == "dynamic"
        print("CACHE_ROLLBACK_WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert (
        result.returncode == 0
        and "CACHE_ROLLBACK_WITHOUT_TRANSFORMERS_OK" in result.stdout
    ), (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_preloaded_transformers_requires_explicit_opt_in():
    result = _run(
        """
        import transformers
        from transformers import modeling_utils

        dtype_context = modeling_utils.local_torch_dtype
        availability = modeling_utils.is_accelerate_available
        from gptqmodel import _accelerate_isolation, hf_compat

        assert not _accelerate_isolation.is_installed()
        assert modeling_utils.local_torch_dtype is dtype_context
        assert modeling_utils.is_accelerate_available is availability
        hf_compat.enable(transformers)
        guarded = modeling_utils.local_torch_dtype
        assert guarded is not dtype_context
        hf_compat.enable(transformers)
        assert modeling_utils.local_torch_dtype is guarded
        assert _accelerate_isolation.is_installed()
        """
    )
    assert result.returncode == 0, result.stderr
