# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendor Transformers 5.26 model families into gptqmodel/models/ports/native.

Usage:
    python scripts/vendor_transformers_ports.py <transformers_src_pkg_dir> <repo_root> <family> [<family> ...] [--refresh]
    python scripts/vendor_transformers_ports.py <transformers_src_pkg_dir> <repo_root> --all --refresh
    python scripts/vendor_transformers_ports.py <transformers_src_pkg_dir> <repo_root> --all --record-patches

The generator is the source of truth for the vendored tree. GPT-QModel's hand edits (5.23-convention
modernizations) live as unified diffs in scripts/vendor_patches/<family>.patch and are applied after
copying, so ``--all --refresh`` reproduces the committed tree byte for byte. To change a vendored file:
edit it, run ``--all --record-patches`` (re-derives every patch from the committed tree against fresh
generator output), and commit the file together with its patch and native/MANIFEST.json.
Without --refresh, existing family directories are kept. ``--all`` means every vendored family
directory already present under <repo_root>.

Reads mappings and class exports from the supplied Transformers 5.26 source
tree without importing Transformers or executing the source files.

Copies configuration/modeling/processing/... modules verbatim, rewrites framework
imports (`from ...x` -> `from transformers.x`), keeps sibling-family relative imports
(`from ..other.x` resolves to ports/native/other), and routes `..auto` to a
package-local registry. Adds the dependency closure (relative imports and
SubConfigSpec default model types). Generates ports/native/auto/_registry.py and
ports/native/MANIFEST.json (sha256 + verbatim/patched/generated for every generated file).
"""

import ast
import difflib
import hashlib
import json
import sys
import tempfile
from functools import cache
from pathlib import Path

import pcre


PATCHES = Path(__file__).resolve().parent / "vendor_patches"
NATIVE_PARTS = ("gptqmodel", "models", "ports", "native")
# Files under ports/native owned by GPT-QModel. Refresh and patch recording
# both exclude these paths so new upstream releases cannot overwrite them.
INDEPENDENT_FAMILIES = {
    "afmoe",
    "apertus",
    "axk2",
    "bailing_hybrid",
    "bart",
    "bloom",
    "clip",
    "codegen",
    "cohere",
    "cohere2",
    "cohere2_moe",
    "cohere_compass",
    "dbrx",
    "decision_transformer",
    "deepseek_ocr2",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v4",
    "deepseek_vl",
    "diffusion_gemma",
    "dots1",
    "dots3_note",
    "ernie4_5",
    "ernie4_5_moe",
    "ernie4_5_vl_moe",
    "exaone4",
    "exaone4_5",
    "falcon",
    "falcon_h1",
    "falcon_mamba",
    "flint",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma3n",
    "gemma4",
    "gemma4_unified",
    "glm",
    "glm4",
    "glm46v",
    "glm4_moe",
    "glm4_moe_lite",
    "glm4v",
    "glm4v_moe",
    "glm5_next",
    "glm_moe_dsa",
    "glm_ocr",
    "glmasr",
    "got_ocr2",
    "gpt2",
    "gpt_bigcode",
    "gpt_neo",
    "gpt_neox",
    "gpt_oss",
    "gptj",
    "granite",
    "granite_swa",
    "granitemoe",
    "granitemoe_swa",
    "granitemoehybrid",
    "helium",
    "hrm_text",
    "hunyuan_v1_dense",
    "hunyuan_v1_moe",
    "hunyuan_vl",
    "hy_v3",
    "idefics2",
    "inkling",
    "internvl",
    "jamba",
    "kimi_k25",
    "kimi_linear",
    "laguna",
    "lfm2",
    "lfm2_moe",
    "lfm2_vl",
    "lfm3",
    "lfm3_vl",
    "llama",
    "llama4",
    "llava",
    "longcat_flash",
    "mimo_v2_flash",
    "minicpm3",
    "minicpmv4_6",
    "minimax",
    "minimax_m2",
    "minimax_m3_vl",
    "ministral3",
    "mistral",
    "mistral3",
    "mixtral",
    "mllama",
    "mpt",
    "muse_glimmer",
    "nemotron_h",
    "nemotron_h_omni",
    "olmo",
    "olmo2",
    "olmo3",
    "olmo_hybrid",
    "olmoe",
    "opt",
    "ovis2",
    "parakeet",
    "phi",
    "phi3",
    "phi4_multimodal",
    "phimoe",
    "pixtral",
    "qwen2",
    "qwen2_5_omni",
    "qwen2_5_vl",
    "qwen2_audio",
    "qwen2_moe",
    "qwen2_vl",
    "qwen3",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_omni_moe",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen4_exp",
    "radio",
    "roberta",
    "seed_oss",
    "siglip",
    "siglip2",
    "smollm3",
    "smolvlm",
    "solar_open",
    "stablelm",
    "starcoder2",
    "timm_wrapper",
    "unlimited_ocr",
    "voxtral",
    "whisper",
    "zamba",
    "zamba2",
}
HAND_WRITTEN = {f"{family}/modeling_{family}.py" for family in INDEPENDENT_FAMILIES} | {
    "MANIFEST.json",
    "NOTICE",
    "__init__.py",
    "_qwen2_multimodal.py",
    "_qwen2_vision.py",
    "_qwen4_components.py",
    "_qwen_delta.py",
    "_qwen_hybrid.py",
    "_qwen_omni_audio.py",
    "_qwen_omni_generation.py",
    "_qwen_omni_thinker.py",
    "auto/__init__.py",
    "auto/_local_registry.py",
    "auto/checkpoint.py",
    "causal_lm_forward.py",
    "classification_config.py",
    "configuration_omni_geometry.py",
    "configuration_vision_geometry.py",
    "decoder_forward.py",
    "decoder_geometry.py",
    "decoder_rotary.py",
    "dense_attention.py",
    "dense_mlp.py",
    "ernie4_5_vl_moe/checkpoint.py",
    "expert_forward.py",
    "liquid_config.py",
    "mamba_scan.py",
    "mlp_schedule.py",
    "phi4_multimodal/audio_encoder.py",
    "qwen2_5_omni/base.py",
    "qwen2_5_omni/talker.py",
    "qwen2_5_omni/thinker.py",
    "qwen2_5_omni/token2wav.py",
    "qwen3_omni_moe/base.py",
    "qwen3_omni_moe/code2wav.py",
    "qwen3_omni_moe/talker.py",
    "qwen3_omni_moe/thinker.py",
}
SRC = MODELS = DEST = None


def _configure(src, repo):
    global SRC, MODELS, DEST
    _source_tables.cache_clear()
    _class_locations.cache_clear()
    SRC = Path(src)  # .../src/transformers
    MODELS = SRC / "models"
    DEST = Path(repo).joinpath(*NATIVE_PARTS)

KEEP = pcre.compile(
    r"^((configuration|modeling|processing|image_processing|video_processing|feature_extraction|tokenization|generation)_.*|english_normalizer)\.py$"
)


# BART uses the RoBERTa tokenizer. All four implementations live in the
# standalone package and are resolved by its class registry.
_LEAF_TOKENIZER_FAMILIES = {"gemma", "gpt2", "llama", "roberta"}
_EXCLUDED_TOKENIZERS = {f"{family}/tokenization_{family}.py" for family in _LEAF_TOKENIZER_FAMILIES | {"bart"}}


# Keep historical import locations and index public classes without importing Tokenicer.
_TOKENICER_PROVIDERS = {
    "clip": {"tokenization_clip.py": ("tokenization_clip", ("CLIPTokenizer",))},
    "codegen": {"tokenization_codegen.py": ("tokenization_codegen", ("CodeGenTokenizer",))},
    "cohere": {"tokenization_cohere.py": ("tokenization_cohere", ("CohereTokenizer",))},
    "gpt_neox": {"tokenization_gpt_neox.py": ("tokenization_gpt_neox", ("GPTNeoXTokenizer",))},
    "parakeet": {"tokenization_parakeet.py": ("tokenization_parakeet", ("ParakeetTokenizer",))},
    "qwen2": {"tokenization_qwen2.py": ("tokenization_qwen2", ("Qwen2Tokenizer",))},
    "qwen3_5": {"tokenization_qwen3_5.py": ("tokenization_qwen3_5", ("Qwen3_5Tokenizer",))},
    "siglip": {"tokenization_siglip.py": ("tokenization_siglip", ("SiglipTokenizer",))},
    "siglip2": {"tokenization_siglip2.py": ("tokenization_siglip2", ("Siglip2Tokenizer",))},
    "whisper": {
        "english_normalizer.py": ("whisper_english_normalizer", ()),
        "tokenization_whisper.py": ("tokenization_whisper", ("WhisperTokenizer",)),
    },
}


def _tokenicer_shims(family):
    return {
        filename: (
            HEADER
            + '# Compatibility import for the tokenizer provider in Tokenicer.\n\n'
            + "import sys\nfrom importlib import import_module\n\n\n"
            + f'sys.modules[__name__] = import_module("tokenicer.compat.native.{module}")\n'
        )
        for filename, (module, _) in _TOKENICER_PROVIDERS.get(family, {}).items()
    }


def family_files(family):
    folder = MODELS / family
    excluded = HAND_WRITTEN | _EXCLUDED_TOKENIZERS
    return sorted(
        path for path in folder.glob("*.py")
        if KEEP.match(path.name)
        and f"{family}/{path.name}" not in excluded
        and path.name not in _TOKENICER_PROVIDERS.get(family, {})
    )


def family_of(model_type):
    special = _source_tables()["SPECIAL_MODEL_TYPE_TO_MODULE_NAME"]
    return special.get(model_type, model_type.replace("-", "_"))


def deps_of(family):
    found = set()
    for path in family_files(family):
        text = path.read_text()
        found.update(pcre.findall(r"from \.\.([a-z0-9_]+)\.", text))
        for mt in pcre.findall(r'SubConfigSpec\([^)]*?model_type="([^"]+)"', text, pcre.S):
            found.add(family_of(mt))
    found.discard("auto")
    return {f for f in found if (MODELS / f).is_dir()}


def closure(families):
    seen, stack = set(), list(families)
    while stack:
        family = stack.pop()
        if family in seen or not (MODELS / family).is_dir():
            continue
        seen.add(family)
        stack.extend(deps_of(family))
    return sorted(seen)


FRAMEWORK = pcre.compile(r"(^|\n)(\s*)from \.\.\.(?=[A-Za-z_])")
FRAMEWORK_BARE = pcre.compile(r"(^|\n)(\s*)from \.\.\. import")
AUTO = pcre.compile(r"from \.\.auto(?:\.[a-z_]+)? import")
INITIALIZATION_IMPORT = pcre.compile(
    r"(?m)^([ \t]*)from transformers(?: import initialization(?: as ([A-Za-z_][A-Za-z0-9_]*))?"
    r"|\.initialization import ([^\n]+))[ \t]*$"
)


def _rewrite_initialization_import(match):
    """Route the framework initializers to the package module, keeping the alias or names."""
    indent, alias, names = match.group(1), match.group(2), match.group(3)
    if names is None:
        return f"{indent}from ...runtime import initialization" + (f" as {alias}" if alias else "")
    return f"{indent}from ...runtime.initialization import {names}"


ABSOLUTE_MODELS = pcre.compile(r"\btransformers\.models\.([a-z0-9_]+)\.")


# Framework helper modules that modeling code must not import. Their contents
# live in the package-owned ``gptqmodel.models.ports.runtime`` module; a
# ``None`` set moves every imported name.
RUNTIME_MOVES = {
    "transformers": ({"is_torch_available"}, "runtime"),
    "transformers.modeling_outputs": (None, "runtime"),
    "transformers.modeling_flash_attention_utils": (None, "runtime"),
    "transformers.modeling_rope_utils": (None, "rope_parameters"),
    "transformers.modeling_utils": ({"ALL_ATTENTION_FUNCTIONS", "slice_logits_to_keep"}, "runtime"),
    "transformers.modeling_layers": (
        {
            "GradientCheckpointingLayer",
            "GenericForQuestionAnswering",
            "GenericForSequenceClassification",
            "GenericForTokenClassification",
        },
        "runtime",
    ),
    "transformers.utils": (
        {
            "IMAGENET_DEFAULT_MEAN",
            "IMAGENET_DEFAULT_STD",
            "IMAGENET_STANDARD_MEAN",
            "IMAGENET_STANDARD_STD",
            "IMAGE_PROCESSOR_NAME",
            "ModelOutput",
            "OPENAI_CLIP_MEAN",
            "OPENAI_CLIP_STD",
            "PROCESSOR_NAME",
            "VIDEO_PROCESSOR_NAME",
            "add_start_docstrings",
            "auto_docstring",
            "logging",
            "PaddingStrategy",
            "TensorType",
            "TransformersKwargs",
            "can_return_tuple",
            "is_torchdynamo_compiling",
            "is_mistral_common_available",
            "is_num2words_available",
            "is_numpy_array",
            "is_soundfile_available",
            "is_timm_available",
            "is_torch_available",
            "is_torch_device",
            "is_torch_dtype",
            "is_torch_tensor",
            "is_torch_xpu_available",
            "is_torchvision_available",
            "is_torchvision_v2_available",
            "is_vision_available",
            "merge_with_config_defaults",
            "requires_backends",
            "safe_load_json_file",
            "to_py_obj",
            "torch_compilable_check",
            "torch_int",
        },
        "runtime",
    ),
    "transformers.utils.generic": (
        {
            "ModelOutput",
            "GeneralInterface",
            "PaddingStrategy",
            "TensorType",
            "TransformersKwargs",
            "can_return_tuple",
            "accepts_precomputed_kwargs",
            "is_flash_attn_requested",
            "is_numpy_array",
            "is_torch_device",
            "is_torch_dtype",
            "is_torch_tensor",
            "maybe_autocast",
            "merge_with_config_defaults",
            "torch_int",
        },
        "runtime",
    ),
    "transformers.integrations.moe": (None, "runtime"),
    "transformers.integrations": ({"use_experts_implementation"}, "runtime"),
    "transformers.processing_utils": (
        {
            "AudioKwargs",
            "BatchFeature",
            "ImagesKwargs",
            "MultiModalData",
            "OmniModalProcessorMixin",
            "OmniModalProcessingKwargs",
            "ProcessingKwargs",
            "ProcessorMixin",
            "TextKwargs",
            "Unpack",
            "VideosKwargs",
            "_UNMARKED",
        },
        "runtime",
    ),
    "transformers.image_processing_utils": (
        {
            "BaseImageProcessor",
            "BatchFeature",
            "get_patch_output_size",
            "get_size_dict",
            "select_best_resolution",
        },
        "runtime",
    ),
    "transformers.image_processing_base": ({"BatchFeature", "ImageProcessingMixin"}, "runtime"),
    "transformers.image_processing_backends": ({"PilBackend", "TorchvisionBackend"}, "runtime"),
    "transformers.video_processing_utils": ({"BaseVideoProcessor"}, "runtime"),
    "transformers.feature_extraction_utils": ({"BatchFeature", "FeatureExtractionMixin"}, "runtime"),
    "transformers.feature_extraction_sequence_utils": ({"SequenceFeatureExtractor"}, "runtime"),
    "transformers.tokenization_utils_base": (
        {
            "AddedToken",
            "AudioInput",
            "BatchEncoding",
            "EncodedInput",
            "EncodedInputPair",
            "PaddingStrategy",
            "PreTokenizedInput",
            "PreTokenizedInputPair",
            "PreTrainedTokenizerBase",
            "TOKENIZER_CONFIG_FILE",
            "TextInput",
            "TextInputPair",
            "TruncationStrategy",
            "_get_prepend_scheme",
        },
        "runtime",
    ),
    "transformers.tokenization_utils_tokenizers": ({"AddedToken", "TokenizersBackend"}, "runtime"),
    "transformers.tokenization_python": ({"PreTrainedTokenizer", "PythonBackend"}, "runtime"),
    "transformers.tokenization_utils": ({"AddedToken", "PreTrainedTokenizer"}, "runtime"),
    "transformers.configuration_utils": (
        {
            "PreTrainedConfig",
            "PretrainedConfig",
            "SubConfigSpec",
            "classproperty",
            "remap_legacy_layer_types",
        },
        "runtime",
    ),
    "transformers.decision": (None, "runtime"),
    "transformers.decision.configuration_utils": ({"DecisionConfig"}, "runtime"),
    "transformers.pytorch_utils": ({"Conv1D", "id_tensor_storage"}, "runtime"),
    "transformers.cache_utils": (None, "runtime"),
    "transformers.generation": (None, "runtime"),
    "transformers.generation.configuration_utils": (None, "runtime"),
    "transformers.generation.continuous_batching.cache": (None, "runtime"),
    "transformers.generation.logits_process": (None, "runtime"),
    "transformers.generation.stopping_criteria": (None, "runtime"),
    "transformers.generation.streamers": (None, "runtime"),
    "transformers.generation.utils": (None, "runtime"),
    "transformers.masking_utils": (None, "runtime"),
    "transformers.vision_utils": (None, "runtime"),
    "transformers.image_utils": (
        {
            "ChannelDimension",
            "ImageInput",
            "ImageType",
            "IMAGENET_DEFAULT_MEAN",
            "IMAGENET_DEFAULT_STD",
            "IMAGENET_STANDARD_MEAN",
            "IMAGENET_STANDARD_STD",
            "OPENAI_CLIP_MEAN",
            "OPENAI_CLIP_STD",
            "PILImageResampling",
            "SizeDict",
            "concatenate_list",
            "get_channel_dimension_axis",
            "get_image_size",
            "get_image_type",
            "infer_channel_dimension_format",
            "is_batched",
            "is_pil_image",
            "is_scaled_image",
            "is_torch_tensor",
            "is_valid_image",
            "is_valid_list_of_images",
            "load_image",
            "make_flat_list_of_images",
            "make_list_of_images",
            "make_nested_list_of_images",
            "to_numpy_array",
            "valid_images",
            "validate_kwargs",
            "validate_preprocess_arguments",
        },
        "runtime",
    ),
    "transformers.image_transforms": (
        {
            "PaddingMode",
            "divide_to_patches",
            "get_image_size",
            "get_resize_output_image_size",
            "get_size_with_aspect_ratio",
            "group_images_by_shape",
            "pad",
            "reorder_images",
            "rescale",
            "resize",
            "split_to_tiles",
            "to_channel_dimension_format",
            "to_pil_image",
        },
        "runtime",
    ),
    "transformers.video_utils": (None, "runtime"),
    "transformers.audio_utils": (None, "runtime"),
    "transformers.utils.constants": (None, "runtime"),
    "transformers.utils.auto_docstring": (None, "runtime"),
    "transformers.utils.type_validators": (None, "runtime"),
    "transformers.utils.chat_template_utils": (None, "runtime"),
    "transformers.utils.logging": (None, "runtime"),
    "transformers.utils.import_utils": (
        {
            "is_mistral_common_available",
            "is_num2words_available",
            "is_soundfile_available",
            "is_timm_available",
            "is_torch_available",
            "is_torch_flex_attn_available",
            "is_torch_greater_or_equal",
            "is_torch_less_or_equal",
            "is_torch_xpu_available",
            "is_torchdynamo_exporting",
            "is_torchvision_available",
            "is_torchvision_v2_available",
            "is_tracing",
            "is_vision_available",
            "requires",
            "requires_backends",
        },
        "runtime",
    ),
    "transformers.utils.output_capturing": ({"OutputRecorder", "capture_outputs"}, "runtime"),
}

RUNTIME_IMPORT = pcre.compile(
    r"^([ \t]*)from (transformers(?:\.(?:cache_utils|generation(?:\.[a-z_]+)*|modeling_[a-z_]+|integrations(?:\.moe)?|masking_utils|vision_utils|image_utils|image_transforms|image_processing_utils|image_processing_base|image_processing_backends|video_utils|video_processing_utils|audio_utils|processing_utils|feature_extraction_utils|feature_extraction_sequence_utils|tokenization_utils_base|tokenization_utils_tokenizers|tokenization_python|tokenization_utils|configuration_utils|decision(?:\.configuration_utils)?|pytorch_utils|utils(?:\.(?:generic|deprecation|output_capturing|import_utils|logging|auto_docstring|constants|type_validators|chat_template_utils))?))?) import "
    r"(\([^)]*\)|[^\n]+)\n",
    pcre.M | pcre.S,
)


def _import_names(block):
    body = block.strip()
    if body.startswith("("):
        body = body[1:-1]
    return [" ".join(part.split()) for part in body.split(",") if part.strip()]


def _render_import(indent, module, names):
    line = f"{indent}from {module} import " + ", ".join(names)
    if len(line) <= 110:
        return line + "\n"
    body = "".join(f"{indent}    {name},\n" for name in names)
    return f"{indent}from {module} import (\n{body}{indent})\n"


def _move_runtime_imports(text):
    """Route modeling helper imports to ``gptqmodel.models.ports.runtime``."""

    def replace(match):
        indent, module, block = match.group(1), match.group(2), match.group(3)
        if module not in RUNTIME_MOVES:
            return match.group(0)
        moved_names, target = RUNTIME_MOVES[module]
        names = _import_names(block)
        if moved_names is None:
            moved, remaining = names, []
        else:
            moved = [name for name in names if name.split()[0] in moved_names]
            remaining = [name for name in names if name.split()[0] not in moved_names]
        if not moved:
            return match.group(0)
        out = ""
        if remaining:
            out += _render_import(indent, module, remaining)
        out += _render_import(indent, f"...{target}", moved)
        return out

    return RUNTIME_IMPORT.sub(replace, text)


NATIVE_BASE = pcre.compile(r"^(class \w+\()PreTrainedModel(\):)", pcre.M)
NATIVE_BASE_IMPORT = (
    "from ..auto import NativeModelBase  # GPT-QModel: vendored classes are library code, not custom code\n"
)


MODULAR_BANNER = pcre.compile(
    r"^#[ \t]*🚨+\n#[ \t]+This file was automatically generated from "
    r"src/transformers/[^\n]+\n(?:#[^\n]*\n){3}#[ \t]*🚨+\n",
    pcre.M,
)


def _pypcre_only(text):
    """PyPcre is the only regular-expression engine (AGENTS.md)."""

    text = pcre.sub(r"(?m)^([ \t]*)import re[ \t]*$", r"\1import pcre", text)
    text = pcre.sub(r"(?m)^([ \t]*)import regex[ \t]*$", r"\1import pcre", text)
    text = pcre.sub(r"(?m)^([ \t]*)from re import ", r"\1from pcre import ", text)
    text = pcre.sub(r"\bre\.", "pcre.", text)
    text = pcre.sub(r"\bregex\.", "pcre.", text)
    # ``import re`` and ``import regex`` can collapse onto one PyPcre import.
    lines = text.splitlines(keepends=True)
    seen = False
    kept = []
    for line in lines:
        if line.strip() == "import pcre":
            if seen:
                continue
            seen = True
        kept.append(line)
    return "".join(kept)


def _port_names(text):
    """Translate upstream API names during port generation."""
    return (
        text.replace("PreTrainedAudioTokenizerBase", "AudioTokenizerBase")
        .replace("PreTrainedConfig", "ConfigBase")
        .replace("PretrainedConfig", "ConfigBase")
        .replace("PreTrainedModel", "ModelBase")
        .replace("PreTrainedTokenizerBase", "TokenizerBase")
        .replace("PreTrainedTokenizerFast", "TokenizersBackend")
        .replace("PreTrainedTokenizer", "PythonBackend")
        .replace("PretrainedModel", "Model")
        .replace("pretrained_model_name_or_path", "src")
        .replace("save_directory", "dst")
        .replace("ALL_ATTENTION_FUNCTIONS", "ALL_ATTN_FUNCTIONS")
        .replace("ALL_MASK_ATTENTION_FUNCTIONS", "ALL_MASK_ATTN_FUNCTIONS")
    )


def rewrite(text):
    text = MODULAR_BANNER.sub("", text, count=1)
    text = ABSOLUTE_MODELS.sub(lambda m: "gptqmodel.models.ports.native." + m.group(1) + ".", text)
    if NATIVE_BASE.search(text):
        # Transformers skips conversion mappings/native init for "custom code" (any class outside
        # transformers.*); the vendored base reports these classes as library code.
        text = NATIVE_BASE.sub(r"\1NativeModelBase\2", text)
        m = pcre.search(r"^from \.\.\.modeling_utils import[^\n]*(\([^)]*\))?\n", text, pcre.M | pcre.S)
        text = text[: m.end()] + NATIVE_BASE_IMPORT + text[m.end():] if m else NATIVE_BASE_IMPORT + text
    text = FRAMEWORK_BARE.sub(r"\1\2from transformers import", text)
    text = FRAMEWORK.sub(r"\1\2from transformers.", text)
    # Model ports and the standalone runtime share the same activation registry.
    text = pcre.sub(r"^([ \t]*)from transformers\.activations import ", r"\1from gptqmodel_torch.activations import ", text, flags=pcre.M)
    text = AUTO.sub("from ..auto import", text)
    text = INITIALIZATION_IMPORT.sub(_rewrite_initialization_import, text)
    text = _move_runtime_imports(text)
    return _port_names(text)


HEADER = (
    "# Vendored from huggingface/transformers v5.26.0 (Apache-2.0) by GPT-QModel.\n"
    "# Do not edit by hand except to keep it on the 5.26 ABI; see docs/transformers5-model-ports.md.\n"
)


def verbatim(family):
    """{file name: text} the generator emits for ``family`` before any GPT-QModel patch."""

    files = {"__init__.py": HEADER}
    for path in family_files(family):
        files[path.name] = HEADER + rewrite(path.read_text())
    return files


def make_patch(family, before, after):
    """Unified diff (a/<family>/<file> -> b/<family>/<file>) of the hand edits to one family."""

    chunks = []
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        if old == new:
            continue
        if old is None or new is None:
            raise SystemExit(f"{family}/{name}: patches may only edit generated files, not add or remove them")
        for text in (old, new):
            if not text.endswith("\n"):
                raise SystemExit(f"{family}/{name}: file must end with a newline")
        chunks.extend(
            difflib.unified_diff(
                old.splitlines(keepends=True), new.splitlines(keepends=True),
                f"a/{family}/{name}", f"b/{family}/{name}", n=3,
            )
        )
    return "".join(chunks)


_HUNK = pcre.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_patch(files, patch, family):
    """Apply a unified diff to {name: text} in place; every hunk must match exactly where it says.

    Returns the names of the patched files.
    """

    lines = patch.splitlines(keepends=True)
    index, patched = 0, set()
    while index < len(lines):
        if not (lines[index].startswith("--- ") and lines[index + 1].startswith("+++ ")):
            raise SystemExit(f"{family}.patch: expected a file header at line {index + 1}")
        name = lines[index + 1][len("+++ "):].strip().split("/", 2)[2]
        if name not in files:
            raise SystemExit(f"{family}.patch edits {name}, which the generator does not emit")
        index += 2
        source = files[name].splitlines(keepends=True)
        result, cursor = [], 0
        while index < len(lines) and lines[index].startswith("@@"):
            match = _HUNK.match(lines[index])
            old_count = 1 if match.group(2) is None else int(match.group(2))
            new_count = 1 if match.group(4) is None else int(match.group(4))
            start = int(match.group(1)) - (0 if old_count == 0 else 1)
            if start < cursor:
                raise SystemExit(f"{family}.patch: overlapping hunks in {name}")
            result.extend(source[cursor:start])
            cursor = start
            index += 1
            while old_count or new_count:
                tag, body = lines[index][:1], lines[index][1:]
                if tag in {" ", "-"}:
                    if cursor >= len(source) or source[cursor] != body:
                        raise SystemExit(f"{family}.patch does not apply to {name} at line {cursor + 1}; re-record it")
                    cursor += 1
                    old_count -= 1
                if tag in {" ", "+"}:
                    result.append(body)
                    new_count -= 1
                if tag not in {" ", "-", "+"}:
                    raise SystemExit(f"{family}.patch: bad hunk line {index + 1}")
                index += 1
        result.extend(source[cursor:])
        files[name] = "".join(result)
        patched.add(name)
    return patched


def vendor(family):
    """Write ``family`` (verbatim generator output plus its recorded patch); return {name: status}."""

    # Normalize before patching: ``record_patches`` derives the patches from the
    # normalized text, so the hunks must be applied to the same text (a hunk whose
    # context covers a rewritten ``import re`` line would not match otherwise).
    files = {name: _pypcre_only(text) for name, text in verbatim(family).items()}
    patch_file = PATCHES / f"{family}.patch"
    patched = apply_patch(files, patch_file.read_text(), family) if patch_file.exists() else set()
    out = DEST / family
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
    shims = _tokenicer_shims(family)
    for name, text in shims.items():
        (out / name).write_text(text)
    statuses = {name: "patched" if name in patched else "verbatim" for name in files}
    statuses.update(dict.fromkeys(shims, "generated"))
    return statuses


def record_patches(families):
    """Re-derive every scripts/vendor_patches/<family>.patch from the committed tree."""

    PATCHES.mkdir(exist_ok=True)
    for family in families:
        before = {name: _pypcre_only(text) for name, text in verbatim(family).items()}
        after = {name: (DEST / family / name).read_text() for name in before if (DEST / family / name).exists()}
        extra = {
            p.name for p in (DEST / family).glob("*.py") if f"{family}/{p.name}" not in HAND_WRITTEN
        } - set(before) - _TOKENICER_PROVIDERS.get(family, {}).keys()
        if extra or set(after) != set(before):
            raise SystemExit(f"{family}: files differ from the generator's set: {sorted(extra or set(before) - set(after))}")
        patch = make_patch(family, before, after)
        patch_file = PATCHES / f"{family}.patch"
        if patch:
            patch_file.write_text(patch)
        elif patch_file.exists():
            patch_file.unlink()
    for patch_file in PATCHES.glob("*.patch"):
        if patch_file.stem not in families:
            raise SystemExit(f"stale patch for a family that is not vendored: {patch_file.name}")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(statuses):
    """native/MANIFEST.json: every generated file -> sha256 and verbatim/patched/generated."""

    manifest = {
        f"{family}/{name}": {"sha256": _sha256(DEST / family / name), "status": status}
        for family, files in sorted(statuses.items())
        for name, status in sorted(files.items())
    }
    manifest["auto/_registry.py"] = {"sha256": _sha256(DEST / "auto" / "_registry.py"), "status": "generated"}
    (DEST / "MANIFEST.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=1) + "\n")


TASK_TABLES = {
    "CONFIG": ("configuration_auto", "CONFIG_MAPPING_NAMES"),
    "MODEL": ("modeling_auto", "MODEL_MAPPING_NAMES"),
    "CAUSAL_LM": ("modeling_auto", "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"),
    "IMAGE_TEXT_TO_TEXT": ("modeling_auto", "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES"),
    "MULTIMODAL_LM": ("modeling_auto", "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES"),
    "PRETRAINING": ("modeling_auto", "MODEL_FOR_PRETRAINING_MAPPING_NAMES"),
    "TEXT_TO_WAVEFORM": ("modeling_auto", "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES"),
    "PROCESSOR": ("processing_auto", "PROCESSOR_MAPPING_NAMES"),
    "IMAGE_PROCESSOR": ("image_processing_auto", "IMAGE_PROCESSOR_MAPPING_NAMES"),
    "VIDEO_PROCESSOR": ("video_processing_auto", "VIDEO_PROCESSOR_MAPPING_NAMES"),
    "FEATURE_EXTRACTOR": ("feature_extraction_auto", "FEATURE_EXTRACTOR_MAPPING_NAMES"),
}


def _mapping_entries(call, tables):
    """Read the literal OrderedDict forms used in the 5.26 auto tables."""
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "OrderedDict":
        raise ValueError(f"Expected OrderedDict at line {call.lineno}")
    entries = {}
    for arg in call.args:
        if not isinstance(arg, (ast.List, ast.Tuple)):
            raise ValueError(f"Expected a literal sequence of mapping entries at line {arg.lineno}")
        for item in arg.elts:
            if isinstance(item, ast.Starred):
                # The multimodal table includes all image-to-text entries first.
                if ast.unparse(item) != "*list(MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.items())":
                    raise ValueError(f"Unsupported table expansion at line {item.lineno}")
                entries.update(tables["MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES"])
            else:
                key, value = ast.literal_eval(item)
                entries[key] = value
    for keyword in call.keywords:
        # configuration_auto prepends an extra mapping with ** unpacking.
        if keyword.arg is not None:
            raise ValueError(f"Expected mapping unpacking at line {keyword.lineno}")
        value = keyword.value
        entries.update(tables[value.id] if isinstance(value, ast.Name) else ast.literal_eval(value))
    return entries


def _table_statements(path):
    for node in ast.parse(path.read_text(), filename=str(path)).body:
        # Processor tables put their overrides in the runtime branch.
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            yield from node.orelse
        else:
            yield node


@cache
def _source_tables():
    """Read base mappings and explicit overrides before optional backend filtering."""
    names = {name for _, name in TASK_TABLES.values()} | {"SPECIAL_MODEL_TYPE_TO_MODULE_NAME"}
    tables = {}
    modules = dict.fromkeys(["auto_mappings", *(module for module, _ in TASK_TABLES.values())])
    for module in modules:
        path = MODELS / "auto" / f"{module}.py"
        for node in _table_statements(path):
            match node:
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    if name.removeprefix("MISSING_") in names:
                        tables[name] = _mapping_entries(value, tables)
                case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="update"), args=[arg])):
                    if name in names:
                        tables[name].update(tables[arg.id] if isinstance(arg, ast.Name) else ast.literal_eval(arg))
    return tables


def _class_name(value):
    """Pick one class name from a mapping value (str, tuple, or backend dict)."""

    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("torchvision") or value.get("pil") or next(iter(value.values()), None)
    if isinstance(value, (tuple, list)):
        return next((item for item in value if item), None)
    return None


def _exports(path):
    """Read a model module's public names without importing its dependencies."""
    source = path.read_text()
    if "__all__" in source:
        for node in ast.parse(source, filename=str(path)).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets):
                return ast.literal_eval(node.value)
    return ()


@cache
def _class_locations():
    tables = _source_tables()
    wanted = {_class_name(value) for _, table in TASK_TABLES.values() for value in tables[table].values()}
    locations = {}
    for path in sorted(MODELS.glob("*/*.py")):
        if not KEEP.match(path.name):
            continue
        for name in _exports(path):
            if name not in wanted:
                continue
            location = (path.parent.name, path.stem)
            if locations.setdefault(name, location) != location:
                raise ValueError(f"Ambiguous export {name}: {locations[name]} and {location}")
    return locations


def _task_entries(families):
    locations = _class_locations()
    for task, (_, table) in TASK_TABLES.items():
        for model_type, value in _source_tables()[table].items():
            if family_of(model_type) not in families:
                continue
            name = _class_name(value)
            if name in locations:
                family, module = locations[name]
                yield task, model_type, family, module, name


def required_families(families):
    """Families providing any class the vendored families' tables reference."""
    return {family for _, _, family, _, _ in _task_entries(families)}


def registry(families):
    """Map model types to classes exported by the selected families."""
    vendored = set(families)
    tables = {key: {} for key in TASK_TABLES}
    for task, model_type, family, module, name in _task_entries(vendored):
        if family in vendored:
            tables[task][model_type] = [f"gptqmodel.models.ports.native.{family}.{module}", _port_names(name)]
    # zai-org/GLM-OCR declares GLM-4.6V's processor in processor_config.json.
    if "glm_ocr" in vendored:
        for key in ("PROCESSOR", "IMAGE_PROCESSOR", "VIDEO_PROCESSOR"):
            if "glm46v" in tables[key]:
                tables[key]["glm_ocr"] = tables[key]["glm46v"]
    tables.update(tokenizer_selection(families))
    return tables


def tokenizer_selection(families):
    """Index declared tokenizer classes independently of checkpoint selection policy."""

    classes = {}
    for family in families:
        for path in sorted((DEST / family).glob("tokenization_*.py")):
            provider = _TOKENICER_PROVIDERS.get(family, {}).get(path.name)
            exports = provider[1] if provider is not None else _exports(path)
            for name in exports:
                classes.setdefault(name, f"gptqmodel.models.ports.native.{family}.{path.stem}")
    return {"TOKENIZER_CLASSES": dict(sorted(classes.items()))}


def vendored_families():
    return sorted(p.name for p in DEST.iterdir() if p.is_dir() and p.name not in {"auto", "__pycache__"})


def statuses_of(family):
    patch_file = PATCHES / f"{family}.patch"
    patched = set()
    if patch_file.exists():
        patched = {line[len("+++ "):].strip().split("/", 2)[2] for line in patch_file.read_text().splitlines() if line.startswith("+++ ")}
    statuses = {name: "patched" if name in patched else "verbatim" for name in verbatim(family)}
    statuses.update(dict.fromkeys(_TOKENICER_PROVIDERS.get(family, {}), "generated"))
    return statuses


def generate(src, repo, requested, refresh):
    """Vendor ``requested`` (plus closure) into <repo>, then write the registry and the manifest."""

    _configure(src, repo)
    families = closure(requested)
    while True:
        extra = required_families(set(families)) - set(families)
        if not extra:
            break
        families = closure(sorted(set(families) | extra))
    DEST.mkdir(parents=True, exist_ok=True)
    written = {}
    for family in families:
        # Existing families are kept unless --refresh is given; with --refresh the recorded
        # patches re-apply GPT-QModel's 5.23 modernizations on top of the fresh copy.
        if (DEST / family).is_dir() and not refresh:
            continue
        written[family] = vendor(family)
    reg = registry(vendored_families())
    (DEST / "auto").mkdir(exist_ok=True)
    (DEST / "auto" / "_registry.py").write_text(
        HEADER + "# Generated: model_type -> (module, class) for vendored families only.\n"
        + "".join(f"{k} = {json.dumps(v, indent=4, sort_keys=True)}\n" for k, v in reg.items())
    )
    write_manifest({family: written.get(family) or statuses_of(family) for family in vendored_families()})
    return families, written


def differences(generated_root, committed_root):
    """Generated files (relative paths) whose bytes differ from, or are missing in, the committed tree."""

    generated = Path(generated_root).joinpath(*NATIVE_PARTS)
    committed = Path(committed_root).joinpath(*NATIVE_PARTS)
    return sorted(
        path.relative_to(generated).as_posix()
        for path in generated.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and (not (committed / path.relative_to(generated)).is_file()
             or path.read_bytes() != (committed / path.relative_to(generated)).read_bytes())
    )


def main(argv):
    flags = {arg for arg in argv[2:] if arg.startswith("--")}
    requested = [arg for arg in argv[2:] if not arg.startswith("--")]
    src, repo = argv[0], argv[1]
    _configure(src, repo)
    if "--all" in flags or "--record-patches" in flags:
        requested = sorted(set(requested) | set(vendored_families()))
    if "--record-patches" in flags:
        record_patches(vendored_families())
        # The recorded patches must reproduce every committed file before the manifest is rewritten.
        with tempfile.TemporaryDirectory() as tmp:
            generate(src, tmp, requested, refresh=True)
            stale = [p for p in differences(tmp, repo) if p != "MANIFEST.json"]
            if stale:
                raise SystemExit(f"recorded patches do not reproduce: {stale}")
        _configure(src, repo)
        write_manifest({family: statuses_of(family) for family in vendored_families()})
        print(json.dumps({"patches": sorted(p.stem for p in PATCHES.glob("*.patch"))}))
        return
    families, written = generate(src, repo, requested, "--refresh" in flags)
    print(json.dumps({"families": len(families), "files": sum(len(v) for v in written.values())}))
    print(" ".join(families))


if __name__ == "__main__":
    main(sys.argv[1:])
