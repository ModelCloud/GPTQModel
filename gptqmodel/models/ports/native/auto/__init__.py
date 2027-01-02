# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-local model registry for the vendored Transformers families.

Vendored composite models resolve sub-configs and sub-models by ``model_type``.
Transformers does that through its global ``transformers.models.auto`` tables,
which would silently return Transformers' own classes. This registry resolves
only to GPT-QModel's vendored classes and fails loudly for anything else. It
never registers anything with Transformers.
"""

from copy import deepcopy
from importlib import import_module
from typing import Literal

from torch import nn

from gptqmodel_torch.checkpoint_keys import TOKEN_EMBEDDING_ALIASES
from gptqmodel_torch.checkpoint_metadata import read_model_config_metadata
from gptqmodel_torch.checkpoint_paths import validate_checkpoint_auth, validate_checkpoint_load_options
from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.tokenization._framework import register_asset_loaders as _register_asset_loaders
from gptqmodel_torch.tokenization._hf_assets import (
    register_owned_providers as _register_owned_providers,
)
from gptqmodel_torch.tokenization._tokenizer_classes import (
    register_tokenizer_class_resolver as _register_tokenizer_class_resolver,
)

from ...model_entry import TypedModelBase
from ...owned_serialized_providers import OWNED_PROVIDERS as _OWNED_PROVIDERS
from ...runtime import ConfigBase, config_format_version
from ...runtime.framework import known_tokenizer_class_names, resolve_framework_class
from . import _local_registry as _local
from . import _registry


class NativeModelBase(TypedModelBase):
    """Base for vendored Transformers models.

    Transformers treats any class outside ``transformers.*`` as custom code and
    then skips its checkpoint conversion mappings (key renames, expert fusion),
    native weight-init and missing-key handling. Vendored classes are the
    library's own model code, so they must behave exactly like it.
    """

    # The canonical runtime leaf is ``token_embedding``; the aliases cover the
    # handful of ports that still keep their released spelling. ``tokens_embed``
    # (OpenAI GPT) and ``input_embedding`` (CPM-Ant) are released spellings
    # that have no shared alias yet.
    _INPUT_EMBEDDING_NAMES = (
        "token_embedding",
        *TOKEN_EMBEDDING_ALIASES,
        "tokens_embed",
        "input_embedding",
    )
    _INPUT_EMBEDDING_LEGACY_NAMES = ("embeddings",)
    _INPUT_EMBEDDING_OWNERS = ("embeddings", "model", "language_model", "base_model")

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        from .checkpoint import canonical_checkpoint_load_config

        config = canonical_checkpoint_load_config(self, state_dict, checkpoint_files, load_config)
        return TypedModelBase._load_checkpoint_weights(self, state_dict, checkpoint_files, config)

    @classmethod
    def is_custom_code(cls) -> bool:
        return cls.is_remote_code()

    def _input_embedding_owners(self):
        """Yield ``self`` and nested modules that can own an embedding, breadth first.

        Composite VLMs nest the text decoder at ``model.language_model`` (or
        ``model.model``), so one level of lookup is not enough.
        """

        owners = self._INPUT_EMBEDDING_OWNERS
        # A LM-head wrapper stores its backbone under ``base_model_prefix``,
        # which is ``transformer`` for GPT-2/OpenAI GPT and ``cpmant`` here.
        prefix = getattr(self, "base_model_prefix", None)
        if isinstance(prefix, str) and prefix and prefix not in owners:
            owners = (*owners, prefix)
        seen = {id(self)}
        queue = [self]
        while queue:
            owner = queue.pop(0)
            yield owner
            for attribute in owners:
                child = getattr(owner, attribute, None)
                if isinstance(child, nn.Module) and id(child) not in seen:
                    seen.add(id(child))
                    queue.append(child)

    def _input_embedding_names(self, owner=None):
        """Canonical names first, then an explicit ``_input_embed_layer`` override.

        The override is read from the module that actually owns the embedding:
        a composite wrapper may inherit a different default than its nested
        text decoder (for example Nemotron-H's inner ``model.embeddings``).
        """

        layer = getattr(self if owner is None else owner, "_input_embed_layer", None)
        if layer and layer not in self._INPUT_EMBEDDING_NAMES:
            return (layer, *self._INPUT_EMBEDDING_NAMES)
        return self._INPUT_EMBEDDING_NAMES

    def _resolve_input_embedding(self):
        owners = tuple(self._input_embedding_owners())
        for owner in owners:
            for name in self._input_embedding_names(owner):
                module = getattr(owner, name, None)
                if isinstance(module, nn.Module):
                    return owner, name, module
        # ``embeddings`` is a legacy leaf spelling. Composite containers such as
        # CLIPTextEmbeddings must keep resolving their canonical token table.
        for owner in owners:
            for name in self._INPUT_EMBEDDING_LEGACY_NAMES:
                module = getattr(owner, name, None)
                if self._is_input_embedding_leaf(module):
                    return owner, name, module
        return None

    def get_input_embeddings(self):
        """Resolve the token embedding by canonical name with legacy fallbacks.

        Transformers' default only looks for ``_input_embed_layer`` (normally
        ``embed_tokens``), which the canonical ``token_embedding`` migration no
        longer matches. Keeping one shared resolver avoids 100+ per-family
        copies and still supports ports that were never migrated.
        """

        resolved = self._resolve_input_embedding()
        if resolved is not None:
            return resolved[2]
        names = (*self._input_embedding_names(), *self._INPUT_EMBEDDING_LEGACY_NAMES)
        raise NotImplementedError(
            f"`get_input_embeddings` found no token embedding on {type(self).__name__}; "
            f"tried {', '.join(names)}."
        )

    def set_input_embeddings(self, value):
        """Replace the token embedding wherever ``get_input_embeddings`` found it."""

        resolved = self._resolve_input_embedding()
        if resolved is not None:
            owner, name, _ = resolved
            setattr(owner, name, value)
            return
        names = (*self._input_embedding_names(), *self._INPUT_EMBEDDING_LEGACY_NAMES)
        raise NotImplementedError(
            f"`set_input_embeddings` found no token embedding on {type(self).__name__}; "
            f"tried {', '.join(names)}."
        )


def _resolve(table, model_type, kind):
    entry = table.get(model_type)
    if entry is None:
        raise ValueError(
            f"GPT-QModel has no vendored {kind} for model_type={model_type!r}. "
            "Port the family into gptqmodel/models/ports/native (see the model-porting skill)."
        )
    module, name = entry
    return getattr(import_module(module), name)


class _LazyMapping(dict):
    """``model_type -> class`` mapping that imports vendored modules on access."""

    def __init__(self, table, kind):
        super().__init__()
        self._table = table
        self._kind = kind

    def __contains__(self, model_type):
        return model_type in self._table

    def __len__(self):
        return len(self._table)

    def __iter__(self):
        return iter(self._table)

    def __getitem__(self, model_type):
        return _resolve(self._table, model_type, self._kind)

    def get(self, model_type, default=None):
        return self[model_type] if model_type in self._table else default

    def keys(self):
        return self._table.keys()

    def items(self):
        return self._table.items()

    def values(self):
        return self._table.values()


CONFIG_MAPPING = _LazyMapping(_local.CONFIG, "config")
MODEL_MAPPING = _LazyMapping(_local.MODEL, "base model")
MODEL_FOR_CAUSAL_LM_MAPPING = _LazyMapping(_local.CAUSAL_LM, "causal LM")


# ---------------------------------------------------------------------------
# Definition loaders. A definition binds one of these through LocalModelLoader;
# each resolves the checkpoint's model_type to a vendored class only.
# ---------------------------------------------------------------------------

_CLASS_INDEX = {}
for _table in (
    _local.CONFIG, _local.MODEL, _local.CAUSAL_LM, _local.IMAGE_TEXT_TO_TEXT,
    _local.MULTIMODAL_LM, _local.PRETRAINING, _local.TEXT_TO_WAVEFORM, _local.PROCESSOR,
    _local.TOKEN_CLASSIFICATION, _local.TEXT_RECOGNITION, _local.DECISION, _local.CTC, _local.AUDIO_TOKENIZATION,
    _local.SEMANTIC_SEGMENTATION,
    _local.DEPTH_ESTIMATION,
    _local.SPEECH_SEQ2SEQ,
    _local.TOKENIZER, _local.IMAGE_PROCESSOR, _local.VIDEO_PROCESSOR, _local.FEATURE_EXTRACTOR,
):
    for _module, _name in _table.values():
        _CLASS_INDEX.setdefault(_name, (_module, _name))
for _name, _module in _registry.TOKENIZER_CLASSES.items():
    _CLASS_INDEX.setdefault(_name, (_module, _name))


def _vendored_pil_entry(name):
    """Return the on-disk PIL sibling entry for a vendored image-processor name.

    ``IMAGE_PROCESSOR`` only indexes the torchvision entry; the PIL module lives
    next to it (``image_processing_<family>`` -> ``image_processing_pil_<family>``).
    Deriving the entry here keeps ``XImageProcessorPil`` resolvable on demand
    instead of requiring every PIL class name in ``_CLASS_INDEX`` up front.
    """

    if not name.endswith("Pil"):
        return None
    entry = _CLASS_INDEX.get(name.removesuffix("Pil"))
    if entry is None:
        return None
    module, _ = entry
    package, _, leaf = module.rpartition(".")
    if "image_processing_" not in leaf or "image_processing_pil_" in leaf:
        return None
    sibling = f"{package}.{leaf.replace('image_processing_', 'image_processing_pil_', 1)}"
    return sibling, name


def _by_name(name):
    """Resolve a class name to a vendored class or a Transformers framework class.

    Model-family classes from ``transformers.models`` are never returned.
    """

    entry = _CLASS_INDEX.get(name) or _vendored_pil_entry(name)
    if entry is not None:
        try:
            return getattr(import_module(entry[0]), entry[1])
        except ImportError:
            # The module may be vendored while an optional backend (for example
            # torchvision) is not installed. Leave it unresolved so the caller
            # can fall back to the sibling backend instead of failing the load.
            return None
        except NameError:
            # Optional-backend modules can also fail while evaluating backend
            # annotations (for example ``tvF.InterpolationMode`` without
            # torchvision). Treat the class as unavailable for the same reason.
            if "processing" not in entry[0]:
                raise
            return None
    return resolve_framework_class(name)


def _checkpoint_file(src, filename, **kwargs):
    """Resolve a checkpoint file without importing checkpoint code."""
    from .....utils.hub import cached_file

    selection = {key: kwargs[key] for key in ("revision", "subfolder", "token", "cache_dir", "local_files_only") if key in kwargs}
    return cached_file(
        src,
        filename,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_gated_repo=False,
        _raise_exceptions_for_connection_errors=False,
        **selection,
    )


def _checkpoint_json(src, filename, **kwargs):
    """Read a checkpoint JSON file (tokenizer/processor config) without importing checkpoint code."""

    import json

    path = _checkpoint_file(src, filename, **kwargs)
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def causal_lm_class_name(model_type):
    """Name of the vendored (Transformers) causal-LM class for ``model_type``, or None."""

    entry = _local.CAUSAL_LM.get(model_type)
    return entry[1] if entry is not None else None


def get_tokenizer_config(src, **kwargs):
    """Return the checkpoint's ``tokenizer_config.json`` (``{}`` when absent) as plain JSON."""

    return _checkpoint_json(src, "tokenizer_config.json", **kwargs)


_MODEL_TYPE_ALIASES = {
    "gpt-sw3": "gpt2",
    "qwen4_dense": "qwen4",
    "qwen4_dense_text": "qwen4_text",
    "qwen4moe": "qwen4_moe",
    "qwen4dense": "qwen4",
}


def _canonical_model_type(model_type):
    return _MODEL_TYPE_ALIASES.get(model_type, model_type)


def _checkpoint_model_type(src, **kwargs):
    # A GGUF checkpoint carries its config in its metadata, not config.json.
    # Forward the selector so the model_type is read from the same file the
    # loader will read.
    selection = {key: kwargs[key] for key in ("revision", "subfolder", "token", "cache_dir", "local_files_only", "gguf_file") if key in kwargs}
    payload = read_model_config_metadata(src, config_format_version=config_format_version(), **kwargs)
    if payload is None:
        payload, _ = ConfigBase.get_config_dict(src, **selection)
    # LeRobot's published PI05 policy uses `type` as its discriminator.
    from ....local import (
        is_donut_vision_checkpoint,
        is_legacy_lighton_ocr,
        is_legacy_ministral,
        is_trocr_vision_checkpoint,
    )

    if is_legacy_ministral(payload):
        return "ministral"
    if is_legacy_lighton_ocr(payload):
        return "lighton_ocr"
    if is_donut_vision_checkpoint(payload):
        return "donut"
    if is_trocr_vision_checkpoint(payload):
        return "trocr_vision"
    # An explicit Transformers model_type always takes precedence.
    if "model_type" not in payload and payload.get("type") == "pi05":
        return "pi05"
    model_type = payload.get("model_type")
    if not model_type:
        raise ValueError(f"{src}: config.json has no model_type")
    return model_type


def _require_vendored_config(config):
    if type(config).__module__.startswith("gptqmodel.models.ports.native."):
        return
    registered = CONFIG_MAPPING.get(getattr(config, "model_type", None))
    if registered is None or not isinstance(config, registered):
        raise TypeError(
            f"{type(config).__name__} is not a vendored GPT-QModel config; load it with NativeConfig"
        )


def _hub_options(auth, kwargs):
    """Keep credential names local to the Hub transport."""
    validate_checkpoint_load_options(auth, kwargs)
    return {**kwargs, "token": auth} if auth is not None else kwargs.copy()


class NativeConfig:
    """Load the checkpoint config with the vendored config class for its model_type."""

    @staticmethod
    def build(model_type, *args, **kwargs):
        return CONFIG_MAPPING[model_type](*args, **kwargs)

    @classmethod
    def load(cls, src, *, auth: str | None = None, **kwargs):
        source_model_type = _checkpoint_model_type(src, **_hub_options(auth, kwargs))
        model_type = _canonical_model_type(source_model_type)
        config_class = CONFIG_MAPPING[model_type]
        config = config_class.load(src, auth=auth, **kwargs)
        if getattr(config, "model_type", None) != model_type:
            config.model_type = model_type
        config.gptqmodel_source_model_type = source_model_type
        return config


_SELECTION_KEYS = ("revision", "subfolder", "token", "cache_dir", "local_files_only", "force_download", "proxies")


class _NativeModel:
    _table = None
    _kind = None

    @classmethod
    def _model_class(cls, config):
        _require_vendored_config(config)
        return _resolve(cls._table, _canonical_model_type(config.model_type), cls._kind)

    @staticmethod
    def _task_config(model_class, config):
        """Build from ``config.text_config`` when the task class is declared on it.

        Mirrors Transformers' auto factory: a composite checkpoint whose task
        class (for example a text-only causal LM) takes the text sub-config is
        built from that sub-config, carrying the parent's quantization config.
        """

        text_config_class = config.sub_configs.get("text_config", None)
        if text_config_class is None or getattr(model_class, "config_class", None) != text_config_class:
            return config
        parent_config = config
        config = deepcopy(config.get_text_config())
        parent_quant = getattr(parent_config, "quantization_config", None)
        if parent_quant is not None:
            config.quantization_config = deepcopy(parent_quant)
        return config

    @classmethod
    def build(cls, config, **kwargs):
        model_class = cls._model_class(config)
        return model_class.build(cls._task_config(model_class, config), **kwargs)

    @classmethod
    def load(cls, src, *, config=None, dtype=None, auth: str | None = None, **kwargs):
        validate_checkpoint_auth(auth)
        if dtype is not None:
            kwargs["dtype"] = dtype
        if config is None:
            selection = {k: v for k, v in kwargs.items() if k in _SELECTION_KEYS or k == "gguf_file"}
            config = NativeConfig.load(src, auth=auth, **selection)
        model_class = cls._model_class(config)
        if cls._table is _local.CAUSAL_LM:
            from ....auto import MODEL_MAP
            from ....local import LocalModelLoader

            definition = MODEL_MAP.get(_canonical_model_type(config.model_type))
            loader = getattr(definition, "loader", None)
            if isinstance(loader, LocalModelLoader) and loader.model_class.rsplit(".", 1)[-1] in (
                "NativeForCausalLM", model_class.__name__,
            ):
                loader.validate_checkpoint(config)
        return model_class.load(src, config=cls._task_config(model_class, config), auth=auth, **kwargs)


class NativeModel(_NativeModel):
    _table, _kind = _local.MODEL, "base model"


class NativeForCausalLM(_NativeModel):
    text_traits = PAGED_TEXT
    _table, _kind = _local.CAUSAL_LM, "causal LM"


class NativeForImageTextToText(_NativeModel):
    _table, _kind = _local.IMAGE_TEXT_TO_TEXT, "image-text-to-text model"


class NativeForMultimodalLM(_NativeModel):
    _table, _kind = _local.MULTIMODAL_LM, "multimodal LM"


class NativeForAudioTokenization(_NativeModel):
    _table, _kind = _local.AUDIO_TOKENIZATION, "audio codec"


class NativeForSemanticSegmentation(_NativeModel):
    objective = Objective.SEMANTIC_SEGMENTATION
    _table, _kind = _local.SEMANTIC_SEGMENTATION, "semantic segmentation model"


class NativeForDepthEstimation(_NativeModel):
    _table, _kind = _local.DEPTH_ESTIMATION, "depth estimation model"


class NativeForTextRecognition(_NativeModel):
    _table, _kind = _local.TEXT_RECOGNITION, "text recognition model"

    @classmethod
    def load(cls, src, *, config=None, dtype=None, auth: str | None = None, **kwargs):
        from ....auto import MODEL_MAP

        validate_checkpoint_auth(auth)
        if config is None:
            selection = {key: value for key, value in kwargs.items() if key in _SELECTION_KEYS}
            config = NativeConfig.load(src, auth=auth, **selection)
        cls._model_class(config)
        if dtype is not None:
            kwargs["dtype"] = dtype
        loader = MODEL_MAP[_canonical_model_type(config.model_type)].loader
        return loader.load(src, config=config, auth=auth, **kwargs)


class NativeForCTC(_NativeModel):
    objective = Objective.CTC
    _table, _kind = _local.CTC, "CTC model"


class NativeForSpeechSeq2Seq(_NativeModel):
    _table, _kind = _local.SPEECH_SEQ2SEQ, "speech sequence-to-sequence model"


class NativeForTokenClassification(_NativeModel):
    objective = Objective.TOKEN_CLASSIFICATION
    _table, _kind = _local.TOKEN_CLASSIFICATION, "token classification model"


class NativeForDecision(_NativeModel):
    _table, _kind = _local.DECISION, "decision model"


class NativeForPreTraining(_NativeModel):
    _table, _kind = _local.PRETRAINING, "pretraining model"


class NativeForTextToWaveform(_NativeModel):
    _table, _kind = _local.TEXT_TO_WAVEFORM, "text-to-waveform model"


_GENERIC_TOKENIZER_NAMES = frozenset({"TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast", "MistralCommonBackend"})

# Headless Qwen-VL text aliases keep the vendored provider declared by their
# definition; the full multimodal aliases are routed through the owned Qwen2
# provider.
_UNQUALIFIED_QWEN_MULTIMODAL_ALIASES = frozenset({"qwen2_vl_text", "qwen2_5_vl_text"})


# Checkpoints with incorrect tokenizer metadata and repositories that require
# the serialized tokenizer graph. These decisions belong to the native loader.
_TOKENIZER_HUB_CLASS_OVERRIDES = {
    "arctic",
    "chatlm",
    "cohere_asr",
    "ernie4_5",
    "ernie4_5_moe",
    "fuyu",
    "h2ovl_chat",
    "hyperclovax",
    "hyperclovax_vision_v2",
    "hyperclovax_vlm",
    "internlm2",
    "internlm3",
    "iquestcoder",
    "jamba",
    "llava",
    "llava_next",
    "minicpm3",
    "minicpmv",
    "minimax_m2",
    "modernbert",
    "modernbert-decoder",
    "molmo",
    "molmo2",
    "nemotron",
    "nvfp4",
    "opencua",
    "openvla",
    "phi3",
    "phi3_v",
    "phimoe",
    "qwen2",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "siglip2",
    "idefics3",
    "smolvlm",
    "step3_vl",
    "vipllava"
}
_TOKENIZER_BACKEND_MODEL_IDS = (
    "stepfun-ai/step-3.7-*",
    "deepseek-ai/deepseek-r1-distill-llama-*",
    "deepseek-ai/deepseek-coder-*",
    "allenai/dolma2-tokenizer",
    "google/umt5-small",
    "naver-clova-ix/donut-*",
    "salesforce/blip2-opt-*",
    "salesforce/blip2-flan-t5-*",
    "salesforce/instructblip-flan-t5-*",
)


def _select_owned_tokenizer_provider(provider, options, model_type):
    """Upgrade a vendored tokenizer provider to its package-owned class.

    Selection is by resolved provider class rather than a model_type allowlist,
    so every checkpoint declaring one of these providers gets the owned class
    (and its saved-graph encoder) when the host supports it.
    """
    from ...gpt_bytelevel import select_owned_provider as select_gpt_bytelevel
    from ...omniasr.tokenization_omniasr import select_owned_provider as select_omniasr
    from ...qwen.tokenization_qwen2 import select_owned_provider as select_qwen2
    from ...qwen3_5_tokenizer import select_owned_provider as select_qwen3_5

    selectors = [select_gpt_bytelevel]
    if model_type not in _UNQUALIFIED_QWEN_MULTIMODAL_ALIASES:
        selectors.append(select_qwen2)
    selectors.append(select_qwen3_5)
    if model_type == "omniasr":
        selectors.append(select_omniasr)

    native_decoder = None
    for select in selectors:
        selected, decoder = select(provider, options)
        if selected is not provider or decoder is not None:
            provider, native_decoder = selected, decoder
            if native_decoder is not None:
                break
    return provider, native_decoder


def _tokenizer_by_name(name):
    """Vendored/framework tokenizer class for a declared name (Transformers 5.23
    ``tokenizer_class_from_name`` aliases), or None. Never ``transformers.models``."""

    from ...runtime import PythonBackend, TokenizerBase, TokenizersBackend

    if not isinstance(name, str) or not name.isidentifier():
        return None
    if name in {"BloomTokenizer", "BloomTokenizerFast", "PythonBackend", "MistralCommonBackend"}:
        # Bloom's classes were removed in 5.x; PythonBackend and (with
        # Tokenicer's explicit ``fix_mistral_regex``) MistralCommonBackend both
        # resolve to the fast backend in AutoTokenizer.
        return TokenizersBackend
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    for candidate in dict.fromkeys((name, name.removesuffix("Fast"), name + "Fast")):
        found = _by_name(candidate)
        if not isinstance(found, type):
            found = legacy_tokenizer_class(candidate)
            if isinstance(found, type):
                # Package-owned legacy tokenizers include plain wrappers such
                # as ``RagTokenizer`` that do not derive from the framework
                # tokenizer base class.
                return found
        if not isinstance(found, type):
            from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

            found = tokenizer_class_from_name(candidate)
        if isinstance(found, type) and issubclass(found, TokenizerBase):
            if found is PythonBackend:
                # Transformers 5.23 maps the resolved abstract Python backend to
                # the serialized backend; the declared alias ``PreTrainedTokenizer``
                # resolves here without carrying the ``PythonBackend`` spelling.
                return TokenizersBackend
            return found
    return None


def _prefer_fast_tokenizer(tokenizer_class, use_fast):
    """Apply ``AutoTokenizer``'s default slow-to-fast upgrade.

    AutoTokenizer builds the ``*TokenizerFast`` counterpart when ``use_fast``
    is not disabled. The package selection previously returned the declared
    slow class, which tokenizes some SentencePiece assets differently (#9266).
    """

    if tokenizer_class is None or use_fast is False:
        return tokenizer_class
    name = getattr(tokenizer_class, "__name__", "")
    if not name.endswith("Tokenizer"):
        return tokenizer_class
    fast = _tokenizer_by_name(name + "Fast")
    if fast is not None and fast is not tokenizer_class and fast.__name__.endswith("Fast"):
        return fast
    if name == "LlamaTokenizer":
        # The package alias for ``LlamaTokenizerFast`` is the slow class, while
        # Transformers builds its tokenizer backend from the SentencePiece
        # model. Match AutoTokenizer's default for these checkpoints (#9266).
        from ...runtime import TokenizersBackend

        return TokenizersBackend
    return tokenizer_class


def _tokenizer_model_type(src, model_type, config, selection):
    if model_type is None:
        model_type = getattr(config, "model_type", None)
    if model_type is None:
        try:
            model_type = _checkpoint_model_type(src, **selection)
        except (OSError, ValueError):
            return None
    return _canonical_model_type(model_type) if model_type is not None else None


class NativeTokenizer:
    """Vendored or framework tokenizer class; checkpoint Python is never imported."""

    @classmethod
    def tokenizer_class(cls, src, *, model_type=None, config=None, **kwargs):
        """Resolve checkpoint declarations and model defaults through package registries.

        Known metadata overrides and serialized byte-level graphs take precedence
        where the declared provider would change token IDs. Resolution never
        imports checkpoint Python.
        """

        import fnmatch

        from ...runtime import TokenizersBackend

        selection = {key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs}
        tokenizer_config = _checkpoint_json(src, "tokenizer_config.json", **selection)
        model_type = _tokenizer_model_type(src, model_type, config, selection)
        model_name = getattr(config, "model_name", None)
        overridden = model_type in _TOKENIZER_HUB_CLASS_OVERRIDES or model_name in _TOKENIZER_HUB_CLASS_OVERRIDES
        entry = _local.TOKENIZER.get(model_type)
        registered_name = entry[1] if entry is not None else None
        registered = _resolve(_local.TOKENIZER, model_type, "tokenizer") if entry is not None else None
        if registered_name is None and model_type in _TOKENIZER_HUB_CLASS_OVERRIDES:
            # 5.23 maps known-wrong-hub model types without an entry to the backend.
            registered_name, registered = "TokenizersBackend", TokenizersBackend
        if registered is not None and registered.__name__ in _GENERIC_TOKENIZER_NAMES:
            registered = TokenizersBackend
        default = registered or TokenizersBackend

        name_or_path = getattr(config, "name_or_path", None)
        name_or_path = name_or_path.lower() if isinstance(name_or_path, str) else ""
        if any(fnmatch.fnmatch(name_or_path, pattern) for pattern in _TOKENIZER_BACKEND_MODEL_IDS):
            return TokenizersBackend

        declared = tokenizer_config.get("tokenizer_class")
        declared = declared if isinstance(declared, str) and declared else None
        hub_class = declared or getattr(config, "tokenizer_class", None)
        hub_class = hub_class if isinstance(hub_class, str) and hub_class else None
        if (
            model_type == "layoutlm"
            and hub_class in {"LayoutLMTokenizer", "LayoutLMTokenizerFast"}
            and _checkpoint_file(src, "tokenizer.json", **selection) is None
        ):
            # Older LayoutLM WordPiece releases ship vocab.txt under this alias.
            hub_class = "BertTokenizer"
        if (
            hub_class is not None
            and hub_class.removesuffix("Fast") == "LlamaTokenizer"
            and (registered_name or "").removesuffix("Fast") != "MistralCommonBackend"
            and not overridden
            and TokenizersBackend._tokenizer_json_has_byte_level(src, **selection)
        ):
            # LlamaTokenizer hardcodes Metaspace; a ByteLevel tokenizer.json needs the backend.
            return TokenizersBackend
        if (
            model_type == "fuyu"
            and declared in {"GPT2Tokenizer", "GPT2TokenizerFast"}
            and TokenizersBackend._tokenizer_json_has_byte_level(src, **selection)
        ):
            # Fuyu's ByteFallback default does not apply to a declared GPT-2 ByteLevel graph.
            return _prefer_fast_tokenizer(_tokenizer_by_name(declared), kwargs.get("use_fast"))
        if hub_class is not None and registered_name is not None and registered_name.removesuffix("Fast") != hub_class.removesuffix("Fast"):
            if registered_name.removesuffix("Fast") not in _GENERIC_TOKENIZER_NAMES:
                found = registered if overridden else _tokenizer_by_name(hub_class) or registered
            else:
                # The registered class is only a generic backend, but the
                # checkpoint can still declare a concrete package-owned class
                # and ship that class's vocabulary instead of tokenizer.json
                # (granite declares GPT2Tokenizer with vocab.json/merges.txt).
                # When tokenizer.json is present, AutoTokenizer ignores the
                # declared hub class and loads the serialized backend.
                found = (
                    None
                    if _checkpoint_file(src, "tokenizer.json", **selection) is not None
                    else _tokenizer_by_name(hub_class)
                )
            if found is not None and found.__name__ not in _GENERIC_TOKENIZER_NAMES:
                return _prefer_fast_tokenizer(found, kwargs.get("use_fast"))
            return TokenizersBackend
        if hub_class is not None:
            found = _tokenizer_by_name(hub_class)
            if found is not None:
                return _prefer_fast_tokenizer(found, kwargs.get("use_fast"))
            auto_map = tokenizer_config.get("auto_map")
            if isinstance(auto_map, (list, tuple)) or (isinstance(auto_map, dict) and "AutoTokenizer" in auto_map):
                exported = known_tokenizer_class_names()
                if hub_class not in exported and hub_class.removesuffix("Fast") not in exported:
                    # Checkpoint-Python tokenizer: tokenizer.json alone cannot
                    # reproduce it. Only the remote-tokenizer path may load it.
                    raise ValueError(
                        f"Checkpoint tokenizer class `{hub_class}` exists only as checkpoint Python; "
                        "GPT-QModel has no package-owned equivalent."
                    )
        return default

    @classmethod
    def load(cls, src, *, model_type=None, auth: str | None = None, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer
        from gptqmodel_torch.tokenization.owned_serialized import enable_owned_serialized_decode

        kwargs = _hub_options(auth, kwargs)
        kwargs.pop("trust_remote_code", None)
        config = kwargs.pop("config", None)
        tokenizer_class = cls.tokenizer_class(src, model_type=model_type, config=config, **kwargs)
        selection = {key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs}
        model_type = _tokenizer_model_type(src, model_type, config, selection)
        provider, native_decoder = _select_owned_tokenizer_provider(tokenizer_class, kwargs, model_type)
        tokenizer = Tokenicer.load_provider(provider, src, **kwargs)
        if native_decoder is not None and type(tokenizer) is provider:
            tokenizer._enable_owned_decode(native_decoder)
        if type(tokenizer) is not provider:
            from ...runtime import TokenizersBackend

            if type(tokenizer) is TokenizersBackend:
                provider = TokenizersBackend
        return enable_owned_serialized_decode(tokenizer, provider, kwargs, model_type=model_type)


_SUB_PROCESSOR_TABLES = {
    "image_processor": (_local.IMAGE_PROCESSOR, "image processor"),
    "video_processor": (_local.VIDEO_PROCESSOR, "video processor"),
    "feature_extractor": (_local.FEATURE_EXTRACTOR, "feature extractor"),
    "audio_processor": (_local.FEATURE_EXTRACTOR, "audio processor"),
}

def _sub_processor_framework(attribute):
    """(framework base class, checkpoint dict reader, declared-type key) for a sub-processor."""

    if attribute == "image_processor":
        from ...runtime import ImageProcessingMixin

        return ImageProcessingMixin, ImageProcessingMixin.get_image_processor_dict, "image_processor_type"
    if attribute == "video_processor":
        from ...runtime import BaseVideoProcessor

        return BaseVideoProcessor, BaseVideoProcessor.get_video_processor_dict, "video_processor_type"
    from ...runtime import FeatureExtractionMixin

    return FeatureExtractionMixin, FeatureExtractionMixin.get_feature_extractor_dict, "feature_extractor_type"


def _image_processor_by_name(name, backend):
    """Transformers 5.23 image-processor naming: ``X`` is the torchvision backend,
    ``XPil`` the PIL backend, and a legacy ``XFast`` means ``X``. The requested
    backend is tried first, then the other one (as ``_load_class_with_fallback``)."""

    if backend is None:
        from ...runtime import is_torchvision_available

        backend = "torchvision" if is_torchvision_available() else "pil"
    base = name.removesuffix("Fast")
    base = base.removesuffix("Pil") if base.endswith("ImageProcessorPil") else base
    torchvision_class = _by_name(base)
    pil_class = _by_name(base + "Pil")
    if pil_class is None and torchvision_class is not None and torchvision_class.__module__.startswith("gptqmodel."):
        # Vendored families keep the PIL backend next to the torchvision one
        # (``image_processing_<family>`` / ``image_processing_pil_<family>``).
        module = torchvision_class.__module__
        package, _, leaf = module.rpartition(".")
        for candidate in (module, f"{package}.{leaf.replace('image_processing_', 'image_processing_pil_', 1)}"):
            try:
                pil_class = getattr(import_module(candidate), base + "Pil", None)
            except ImportError:
                pil_class = None
            if pil_class is not None:
                break
    ordered = (pil_class, torchvision_class) if backend == "pil" else (torchvision_class, pil_class)
    for found in ordered:
        if isinstance(found, type):
            return found
    return _by_name(name) if name.endswith("Fast") else None


def _declared_sub_processor_class(attribute, src, config, backend, **kwargs):
    """Class named by the checkpoint for one sub-processor, resolved package-locally.

    Mirrors Transformers 5.23 ``AutoImageProcessor`` / ``AutoVideoProcessor`` /
    ``AutoFeatureExtractor``: the declared ``*_type`` in the nested
    ``processor_config.json`` entry or the legacy per-processor file, then the
    legacy cross-kind inference, then the model config's ``*_type``. Names are
    resolved through ``_by_name`` only (vendored or framework classes), so a
    checkpoint can never select a ``transformers.models`` class; ``None`` when
    nothing resolvable is declared.
    """

    base_class, read_dict, type_key = _sub_processor_framework(attribute)
    selection = {key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs}
    try:
        payload, _ = read_dict(src, **selection)
    except (OSError, ValueError):
        payload = {}
    names = [payload.get(type_key)]
    if attribute == "image_processor" and isinstance(payload.get("feature_extractor_type"), str):
        names.append(payload["feature_extractor_type"].replace("FeatureExtractor", "ImageProcessor"))
    if attribute == "video_processor" and isinstance(payload.get("image_processor_type"), str):
        names.append(payload["image_processor_type"].replace("ImageProcessor", "VideoProcessor"))
    names.append(getattr(config, type_key, None))
    for name in names:
        if not isinstance(name, str) or not name:
            continue
        found = _image_processor_by_name(name, backend) if attribute == "image_processor" else _by_name(name)
        if isinstance(found, type) and issubclass(found, base_class):
            return found
    return None


def _validate_processor_options(backend, kwargs):
    if "use_fast" in kwargs:
        raise TypeError("Unexpected processor option `use_fast`. Select `backend` instead.")
    if backend is not None and backend not in ("pil", "torchvision"):
        raise ValueError("Image processor backend must be 'pil' or 'torchvision'.")


class NativeProcessor:
    """Assemble the vendored processor from vendored sub-processors."""

    @classmethod
    def sub_processor_class(cls, processor_class, attribute, src, *, model_type, config=None, backend=None, **kwargs):
        """Package-local class for one non-tokenizer sub-processor.

        Order: the checkpoint's declared type (resolved through ``_by_name``),
        then the vendored ``model_type`` table, then the processor class's own
        ``<attribute>_class`` name. Never a ``transformers.models`` class.
        """

        sub_class = _declared_sub_processor_class(attribute, src, config, backend, **kwargs)
        if sub_class is not None:
            return sub_class
        table, kind = _SUB_PROCESSOR_TABLES[attribute]
        if model_type in table:
            if attribute == "image_processor":
                found = _image_processor_by_name(table[model_type][1], backend)
                if isinstance(found, type):
                    return found
            return _resolve(table, model_type, kind)
        declared = getattr(processor_class, f"{attribute}_class", None)
        if isinstance(declared, str):
            found = _image_processor_by_name(declared, backend) if attribute == "image_processor" else _by_name(declared)
            if found is not None:
                return found
        return _resolve(table, model_type, kind)

    @classmethod
    def load(
        cls, src, *, config=None, tokenizer=None, auth: str | None = None,
        backend: Literal["pil", "torchvision"] | None = None, **kwargs,
    ):
        """Load a processor, optionally selecting its preferred image backend."""
        _validate_processor_options(backend, kwargs)
        kwargs.pop("trust_remote_code", None)
        hub_options = _hub_options(auth, kwargs)
        model_type = getattr(config, "model_type", None) or _checkpoint_model_type(src, **hub_options)
        model_type = _canonical_model_type(model_type)
        if model_type in _local.PROCESSOR_LOADERS:
            processor = _resolve(_local.PROCESSOR_LOADERS, model_type, "processor")
            if backend is not None:
                kwargs["backend"] = backend
            return processor.load(src, config=config, tokenizer=tokenizer, auth=auth, **kwargs)
        declared = None
        for filename in ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json"):
            declared = _checkpoint_json(src, filename, **hub_options).get("processor_class")
            if isinstance(declared, str) and declared:
                break
        processor_class = _by_name(declared) if declared else None
        if processor_class is None:
            if model_type not in _local.PROCESSOR and model_type in CONFIG_MAPPING:
                if model_type in _local.FEATURE_EXTRACTOR:
                    extractor = _resolve(_local.FEATURE_EXTRACTOR, model_type, "feature extractor")
                    return extractor.load(src, auth=auth, **kwargs)
                if _checkpoint_json(src, "tokenizer_config.json", **hub_options):
                    return tokenizer if tokenizer is not None else NativeTokenizer.load(src, auth=auth, **kwargs)
            processor_class = _resolve(_local.PROCESSOR, model_type, "processor")
        components = {}
        for attribute in processor_class.get_attributes():
            if "tokenizer" in attribute:
                components[attribute] = tokenizer if tokenizer is not None else NativeTokenizer.load(
                    src, auth=auth, **kwargs
                )
                continue
            sub_class = cls.sub_processor_class(
                processor_class, attribute, src, model_type=model_type, config=config, backend=backend, **hub_options
            )
            components[attribute] = sub_class.load(src, auth=auth, **kwargs)
        processor_dict, extra = processor_class.get_processor_dict(src, **hub_options)
        return processor_class.from_dict(processor_dict, **{**extra, **components})


_register_tokenizer_class_resolver(_by_name)
_register_owned_providers(_OWNED_PROVIDERS)


__all__ = [
    "NativeModelBase",
    "NativeConfig",
    "NativeForAudioTokenization",
    "NativeForCTC",
    "NativeForSemanticSegmentation",
    "NativeForDepthEstimation",
    "NativeForTextRecognition",
    "NativeForCausalLM",
    "NativeForDecision",
    "NativeForSpeechSeq2Seq",
    "NativeForImageTextToText",
    "NativeForMultimodalLM",
    "NativeForPreTraining",
    "NativeForTextToWaveform",
    "NativeForTokenClassification",
    "NativeModel",
    "NativeProcessor",
    "NativeTokenizer",
    "CONFIG_MAPPING",
    "MODEL_FOR_CAUSAL_LM_MAPPING",
    "MODEL_MAPPING",
    "causal_lm_class_name",
    "get_tokenizer_config",
]

_register_asset_loaders(config=NativeConfig, tokenizer=NativeTokenizer)
