# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Build tiny random-weight models from a checkpoint's own config and remote code.

Several model families in issue #4093 only exist as ``trust_remote_code``
architectures. Their checkpoints are far too large to quantize in a unit test,
so these helpers derive a tiny config from the checkpoint's ``config.json`` and
instantiate the checkpoint's own modeling classes, exactly the repro method the
issue used. The fixtures are local paths; callers skip with a precise reason
when a path is unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.remote_code import get_class_from_dynamic_module


# Old remote model files import optional runtime kernels at module import time.
# The fixtures disable those code paths, so the imports only need to succeed.
_REMOTE_IMPORT_PRELUDE = '''
import sys as _fixture_sys
import types as _fixture_types

def _fixture_module(name, **attrs):
    module = _fixture_sys.modules.get(name)
    if module is None:
        module = _fixture_types.ModuleType(name)
        _fixture_sys.modules[name] = module
    for key, value in attrs.items():
        if not hasattr(module, key):
            setattr(module, key, value)
    return module

_flash = _fixture_module(
    "flash_attn.flash_attn_interface",
    flash_attn_unpadded_func=lambda *args, **kwargs: None,
    flash_attn_varlen_func=lambda *args, **kwargs: None,
)
_fixture_module("flash_attn", flash_attn_interface=_flash)
_fixture_module("einops", rearrange=lambda *args, **kwargs: None)
'''


# Lowercase frequency order so a small ``vocab_size`` still covers the letters
# an ordinary prose probe needs. Keep in sync with ``tiny_tokenizer._LETTERS``.
_ALPHABET = "etaoinshrdlucmfwypvbgkjqxz" + "etaoinshrdlucmfwypvbgkjqxz".upper() + "0123456789.,!? "


def build_wordlevel_tokenizer(vocab_size: int = 128) -> TokenizersBackend:
    """A reload-safe tiny tokenizer for the fixture checkpoints below.

    The name predates #6386. Transformers 5 rebuilds a *saved* ``WordLevel``
    model as a ``BPE`` without an unknown token, so the reloaded tokenizer
    encodes ordinary prose to nothing and ``load_hf_tokenizer`` rejects the
    checkpoint. A byte-level BPE survives the round trip. The special tokens
    and their ids (``<s>``=0, ``</s>``=1, ``<unk>``=2, ``<pad>``=3) are
    unchanged, and every id stays below ``vocab_size``.
    """

    special_tokens = ["<s>", "</s>", "<unk>", "<pad>"]
    alphabet = list(_ALPHABET[: max(1, vocab_size - len(special_tokens))])
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["".join(alphabet) * 2],
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            initial_alphabet=alphabet,
        ),
    )
    return TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )


def _copy_remote_code(source: Path, target: Path) -> None:
    for path in sorted(source.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        (target / path.name).write_text(_REMOTE_IMPORT_PRELUDE + text, encoding="utf-8")


def _build_tiny_ported_model(
    source: Path,
    target: Path,
    overrides: Mapping[str, Any],
    *,
    dtype: torch.dtype,
) -> Optional[Path]:
    from gptqmodel.models.local import _local_class, local_model_loader_for_config

    payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    loader = local_model_loader_for_config(payload)
    if loader is None:
        return None

    payload.update(overrides)
    payload.pop("auto_map", None)
    payload.pop("torch_dtype", None)
    payload["dtype"] = str(dtype).removeprefix("torch.")
    config = _local_class(loader.config_class).from_dict(payload)
    config._attn_implementation = "eager"
    model = loader.from_config(config).to(dtype=dtype).eval()
    model.save_pretrained(target)
    build_wordlevel_tokenizer(int(getattr(config, "vocab_size", 128))).save_pretrained(target)
    return target


def build_tiny_remote_model(
    source: str | Path,
    target: str | Path,
    overrides: Mapping[str, Any],
    *,
    model_class_ref: Optional[str] = None,
    architecture: Optional[str] = None,
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Materialize a tiny checkpoint of a remote-code family under ``target``.

    Families with a package-owned port are built from that port and saved
    without checkpoint Python: GPT-QModel no longer patches Transformers so
    Transformers-4-era remote code can run.
    """

    source = Path(source)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    ported = _build_tiny_ported_model(source, target, overrides, dtype=dtype)
    if ported is not None:
        return ported

    _copy_remote_code(source, target)

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        source, trust_remote_code=True, local_files_only=True
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    for attr in ("dtype", "torch_dtype"):
        if hasattr(config, attr):
            setattr(config, attr, dtype)
    config._attn_implementation = "eager"

    class_ref = model_class_ref
    if class_ref is None:
        class_ref = config.auto_map["AutoModelForCausalLM"]
    model_cls = get_class_from_dynamic_module(class_ref, str(target))
    if architecture is not None:
        config.architectures = [architecture]
        # The auto_map entry names the module *file* and class, not the
        # importable `transformers_modules.<dir>.<file>` path.
        config.auto_map["AutoModelForCausalLM"] = f"{class_ref.split('.')[0]}.{architecture}"

    model = model_cls(config)
    model = model.to(dtype=dtype).eval()
    model.save_pretrained(target)
    build_wordlevel_tokenizer(int(getattr(config, "vocab_size", 128))).save_pretrained(target)
    return target


def build_tiny_qwen2_vl(source: str | Path, target: str | Path) -> Path:
    """Materialize a tiny native Qwen2-VL checkpoint (decoder + vision tower).

    Used by the AWQ rotary tests: Qwen2-VL keeps the decoder rotary on
    ``model.language_model.rotary_emb``, which is the layout those tests need.
    The per-layer attention-type list and ``mrope_section`` are shrunk with the
    decoder so the config passes its own validation.
    """

    import shutil

    from gptqmodel.models.ports.native.qwen2_vl.configuration_qwen2_vl import Qwen2VLConfig
    from gptqmodel.models.ports.native.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration

    source = Path(source)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    config = Qwen2VLConfig.from_pretrained(source)
    text = config.text_config
    text.hidden_size = 128
    text.intermediate_size = 256
    text.num_hidden_layers = 2
    text.num_attention_heads = 4
    text.num_key_value_heads = 4
    text.head_dim = 32
    text.vocab_size = 128
    text.max_position_embeddings = 64
    text.bos_token_id = 1
    text.eos_token_id = 2
    if hasattr(text, "layer_types"):
        text.layer_types = ["full_attention"] * 2
    # `mrope_section` must sum to `head_dim // 2`; the checkpoint's [16, 24, 24]
    # describes its 128-wide head, not the tiny 32-wide one.
    rope = dict(getattr(text, "rope_scaling", None) or {})
    if rope:
        rope["mrope_section"] = [8, 4, 4]
        text.rope_scaling = rope
    vision = config.vision_config
    vision.depth = 1
    vision.embed_dim = 32
    vision.hidden_size = 32
    vision.intermediate_size = 64
    vision.num_heads = 4
    config._attn_implementation = "eager"

    Qwen2VLForConditionalGeneration(config).eval().save_pretrained(target)
    build_wordlevel_tokenizer(128).save_pretrained(target)
    for name in ("preprocessor_config.json", "chat_template.json"):
        fixture = source / name
        if fixture.is_file():
            shutil.copy(fixture, target / name)
    return target
