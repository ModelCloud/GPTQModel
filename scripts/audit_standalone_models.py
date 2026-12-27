#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inventory MODEL_MAP loaders, architecture requirements and standalone token-ID entry points.

Run in the project's development environment. The audit constructs no weights, reads no
checkpoint and makes no network requests. --json writes one row per registered model type.
"""

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from functools import cache
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PORTS = "gptqmodel.models.ports."
sys.path.insert(0, str(ROOT))

# Pinned releases whose checkpoint model_type differs from their MODEL_MAP key.
PUBLISHED_CHECKPOINT_ROUTES = {
    "marin": {
        "repository": "marin-community/marin-32b-base",
        "revision": "f19b346615212ff9a6d92c10861a9cdb100cbf97",
        "model_type": "qwen3",
    },
}

DIFFUSION = {"diffusion_gemma", "dream", "llada2_moe", "nemotron_labs_diffusion"}
SPECIAL_TASK = {
    "musicgen_decoder": "parallel audio codebooks",
    "musicgen_melody_decoder": "parallel audio codebooks",
    "moshi": "temporal decoder for text or fused embeddings",
    "chatglm": "text decoding",
    "glm4v_moe_text": "headless text representations",
    "qwen2_5_omni": "multimodal text and waveform synthesis",
    "qwen3_omni_moe": "multimodal text and waveform synthesis",
    "lfm3_omni": "multimodal text and audio codes",
    "decision_transformer": "trajectory prediction",
    "jev": "option scoring",
    "openvla": "vision-conditioned action prediction",
    "prismatic": "vision-conditioned action prediction",
    "locateanything": "multimodal localization and block prediction",
    "qwen2_vl_text": "headless text representations",
    "qwen2_5_vl_text": "headless text representations",
}
# Several wrapper definitions can select multiple implementations from checkpoint metadata.
# Recording the selection boundary preserves these alternatives in the public inventory.
COMPOSITE = {
    "fuyu",
    "git",
    "kimi_k3",
    "mimo_v2",
    "agnes",
    "aria",
    "cohere_compass",
    "dots3_note",
    "internvl_chat",
    "minicpmo",
    "minicpmv",
    "nemotronh_nano_omni_reasoning_v3",
    "ovis",
    "ovis2",
    "ovis2_5",
    "ovis2_6_moe",
    "ovis2_6_next",
    "phi4mm",
    "phi4_multimodal",
    "llava_qwen2",
    "qwen_drive",
    "deepseek_vl_v2",
    "mage_vl",
    "minimax_m3_vl",
}


@cache
def source(module):
    relative = Path(*module.split("."))
    for path in (ROOT / relative.with_suffix(".py"), ROOT / relative / "__init__.py"):
        if path.is_file():
            return path
    return None


@cache
def imports(module):
    """Syntactic module edges and directly declared upstream symbol references, including guarded imports."""
    path = source(module)
    refs, local, exports, classes = set(), set(), {}, set()
    if path is None:
        return refs, local, exports, classes
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    public_nodes = set(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node in public_nodes:
            classes.add(node.name)
        if isinstance(node, ast.ImportFrom):
            target = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            for item in node.names:
                name = f"{target}.{item.name}"
                if node in public_nodes:
                    exports[item.asname or item.name] = name
                if target == "transformers" or target.startswith("transformers."):
                    refs.add(name)
                if target.startswith(PORTS):
                    local.add(target)
                    if source(name):
                        local.add(name)
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "transformers" or item.name.startswith("transformers."):
                    refs.add(item.name)
                if item.name.startswith(PORTS):
                    local.add(item.name)
    return refs, local, exports, classes


def concrete_source(path):
    seen = set()
    while path not in seen:
        seen.add(path)
        module, _, name = path.rpartition(".")
        _, _, exports, classes = imports(module)
        if name in classes or name not in exports:
            break
        path = exports[name]
    return path


def import_closure(modules):
    result, seen = set(), set()
    todo = list(modules)
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        seen.add(mod)
        refs, local, _, _ = imports(mod)
        result.update(refs)
        todo.extend(local - seen)
    return result


def category(ref):
    name = ref.lower()
    if ".models." in name:
        return "upstream architecture"
    for kind, fragments in [
        ("configuration", ("configuration", "pretrainedconfig", "autoconfig", "ropeparameters")),
        (
            "model lifecycle and initialization",
            ("pretrainedmodel", "modeling_utils", "initialization", "pytorch_utils"),
        ),
        ("attention, masks and positions", ("attention", "masking", "rope", "rotary")),
        ("state and cache", ("cache",)),
        ("generation", ("generation", "logitsprocessor", "stoppingcriteria")),
        ("model outputs and loss", ("output", "loss")),
        (
            "processors and tokenization",
            ("tokeniz", "processing", "processor", "image_", "video_", "audio_", "feature_extraction"),
        ),
        ("activations, layers and kernels", ("activations", "modeling_layers", "integrations", "kernel")),
    ]:
        if any(fragment in name for fragment in fragments):
            return kind
    return "utilities and other APIs"


def model_entry(key, loader, auto):
    path = loader.model_class
    module, _, name = path.rpartition(".")
    canonical = auto._canonical_model_type(key)
    if module == PORTS + "native.auto":
        factory = getattr(auto, name)
        entry = factory._table.get(canonical)
        if entry is None:
            return path, "metadata-selected loader"
        return ".".join(entry), factory._kind
    if name == "LlamaAliasForCausalLM":
        llama = import_module(module)
        config = llama._config_class(key)
        cls = llama._model_class(object.__new__(config))
        return f"{cls.__module__}.{cls.__name__}", "causal LM"
    if name in {"Qwen2VLModelLoader", "Qwen2_5_VLModelLoader"}:
        entry = auto._local.MODEL[canonical] if key.endswith("_text") else auto._local.IMAGE_TEXT_TO_TEXT[canonical]
        return ".".join(entry), "base model" if key.endswith("_text") else "image-text-to-text model"
    if name == "RWModelLoader":
        return PORTS + "native.falcon.modeling_falcon.FalconForCausalLM", "causal LM"
    if name == "KimiModelFactory" and key == "kimi_k3":
        return PORTS + "kimi_k3.modeling_kimi_k3.KimiK3ForConditionalGeneration", "multimodal LM"
    if name == "UnlimitedOcrForConditionalGeneration":
        return (
            PORTS + "native.unlimited_ocr.modeling_unlimited_ocr.UnlimitedOcrForConditionalGeneration",
            "multimodal LM",
        )
    return concrete_source(path), type(loader).__name__


def task(key, path, kind):
    if key.lower() in DIFFUSION:
        return "diffusion language modeling"
    if key in SPECIAL_TASK:
        return SPECIAL_TASK[key]
    if kind == "StandaloneDecoderLoader":
        return "standalone decoder with optional encoder context"
    if kind == "base model":
        return "representation or task-specific output"
    if (
        key in COMPOSITE
        or "ForConditionalGeneration" in path
        or kind in {"image-text-to-text model", "multimodal LM", "speech sequence-to-sequence model"}
    ):
        return "conditional generation"
    if kind == "metadata-selected loader":
        return kind
    return "text decoding"


class _RefuseFramework(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"transformers", "gptqmodel", "tiktoken", "sentencepiece"}:
            raise ModuleNotFoundError(f"Standalone boundary imports {fullname}")
        return None


def probe(wheel=None):
    """Evaluate the selector independently of the integration package and its import cache."""
    sys.meta_path.insert(0, _RefuseFramework())
    if wheel is not None:
        sys.path.insert(0, str(wheel))
        import gptqmodel_torch

        if Path(gptqmodel_torch.__file__).parent.parent != wheel:
            raise RuntimeError(f"The standalone runtime was not loaded from {wheel}")
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.llama import decoder_class, supported_model_types

    declared = set(supported_model_types())
    result = {}
    for key in json.load(sys.stdin):
        try:
            config = {"model_type": key}
            if key == "whisper":
                config["architectures"] = ["WhisperForCausalLM"]
            cls = decoder_class(config)
            result[key] = [key in declared, f"{cls.__module__}.{cls.__name__}", None, calibration_plan(key) is not None]
        except Exception as exc:
            # Report broken registrations alongside missing ones so one bad import
            # cannot hide the rest of the inventory.
            missing = isinstance(exc, ValueError) and key not in declared
            error = None if missing else f"{type(exc).__name__}: {exc}"
            result[key] = [key in declared, None, error, False]
    print(json.dumps(result))


_STATE_METHODS = {
    "compressed attention": {"update_compressed_states", "get_compression_tail", "update_compressed_kv"},
    "convolution state": {"get_conv_state", "update_conv_state"},
    "recurrent attention or SSM": {
        "get_recurrent_state",
        "update_recurrent_state",
        "get_linear_cache",
        "set_linear_cache",
    },
    "cross-attention": {"cross_attn", "crossattention", "encoder_attn", "cross_attention_cache"},
    "expert routing": {"experts", "shared_experts", "num_experts_per_tok", "top_k_experts"},
    "windowed attention": {"sliding_window", "sliding_window_size", "sliding_window_pattern"},
    "multiple input modalities": {"vision_tower", "vision_model", "audio_tower", "audio_encoder", "vision_encoder"},
    "position scaling or bias": {"rotary_emb", "rotary_pos_emb", "alibi", "position_bias", "relative_attention_bias"},
}


@cache
def architecture_evidence(module):
    """Return features referenced in the selected source file, including alternative configurations."""
    tree = ast.parse(source(module).read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    return sorted(key for key, symbols in _STATE_METHODS.items() if symbols & names)


def _run_probe(keys, wheel):
    command = [sys.executable, __file__, "--probe"]
    if wheel is not None:
        command.extend(("--wheel", str(wheel)))
    completed = subprocess.run(command, input=json.dumps(keys), text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(completed.stdout)


def inventory(*, wheel=None, check_order=False):
    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel.models.ports.native import auto

    keys = sorted(MODEL_MAP)
    standalone_models = _run_probe(keys, wheel)
    if check_order:
        reversed_models = _run_probe(keys[::-1], wheel)
        changed = [key for key in keys if standalone_models[key] != reversed_models[key]]
        if changed:
            raise RuntimeError(f"Standalone registry results changed with import order: {', '.join(changed)}")
    rows = {}
    for key, definition in sorted(MODEL_MAP.items()):
        loader = definition.loader
        selected, kind = model_entry(key, loader, auto)
        selected = concrete_source(selected)
        selected_module = selected.rpartition(".")[0]
        config_module = loader.config_class.rpartition(".")[0]
        if config_module == PORTS + "native.auto":
            entry = auto._local.CONFIG.get(auto._canonical_model_type(key))
            if entry:
                config_module = entry[0]
        dependencies = import_closure([selected_module, config_module])
        direct = imports(selected_module)[0] | imports(config_module)[0]
        declared, standalone, standalone_error, calibrated = standalone_models[key]
        plan = repr(getattr(definition, "module_tree", "")).lower()
        groups = {category(ref) for ref in dependencies}
        rows[key] = {
            "definition": f"{definition.__module__}.{definition.__name__}",
            "config_loader": loader.config_class,
            "model_loader": loader.model_class,
            "selected_port": selected,
            "model_alternatives": [
                PORTS + "kimi_k3.modeling_kimi_linear.KimiLinearForCausalLM",
                PORTS + "native.kimi_linear.modeling_kimi_linear.KimiLinearForCausalLM",
            ]
            if key == "kimi_linear"
            else [],
            "model_source": str(source(selected_module).relative_to(ROOT)),
            "config_source": str(source(config_module).relative_to(ROOT)),
            "architecture_features_in_model_source": architecture_evidence(selected_module),
            "direct_transformers_symbols": sorted(direct),
            "direct_framework_groups": sorted({category(x) for x in direct}),
            "task": task(key, selected, kind),
            "loader_kind": kind,
            "projection_plan_mentions_experts": "expert" in plan,
            "projection_plan_mentions_recurrence": any(
                n in plan for n in ("mamba", "linear_attn", "recurrent", "ssm", "conv1d")
            ),
            "standalone_registered": declared,
            "standalone_decoder": standalone,
            "standalone_import_error": standalone_error,
            "standalone_calibrated_gptq": calibrated,
            "published_checkpoint_route": PUBLISHED_CHECKPOINT_ROUTES.get(key),
            "processor_loader": loader.processor_class,
            "tokenizer_loader": loader.tokenizer_class,
            "framework_groups": sorted(groups),
            "transformers_symbols": sorted(dependencies),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write full machine-readable evidence to this path")
    parser.add_argument("--wheel", type=Path, help="probe a built standalone wheel in both registry orders")
    parser.add_argument(
        "--require-all", action="store_true", help="require every registry entry to resolve in both registry orders"
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    wheel = args.wheel.resolve() if args.wheel is not None else None
    if wheel is not None and not wheel.is_file():
        parser.error(f"wheel does not exist: {wheel}")
    if args.probe:
        probe(wheel)
        return
    with redirect_stdout(sys.stderr):
        rows = inventory(wheel=wheel, check_order=args.require_all or wheel is not None)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    standalone = [k for k, v in rows.items() if v["standalone_decoder"]]
    print(f"Registry entries: {len(rows)}")
    print(f"Declared standalone registry entries: {sum(row['standalone_registered'] for row in rows.values())}")
    print(f"Importable standalone decoders: {len(standalone)} ({', '.join(standalone)})")
    calibrated = [key for key, row in rows.items() if row["standalone_calibrated_gptq"]]
    print(f"Standalone calibrated GPTQ plans: {len(calibrated)} ({', '.join(calibrated)})")
    published = [
        f"{key} uses {route['model_type']}"
        for key, row in rows.items()
        if (route := row["published_checkpoint_route"]) and rows[route["model_type"]]["standalone_decoder"]
    ]
    if published:
        print(f"Published checkpoints using another registered model type: {len(published)} ({', '.join(published)})")
    missing = [k for k, v in rows.items() if not v["standalone_registered"] or not v["standalone_decoder"]]
    print(f"Registry entries without an importable registration: {len(missing)}")
    for key, row in rows.items():
        if row["standalone_import_error"]:
            print(f"  {key}: {row['standalone_import_error']}")
    for label, counts in [
        ("Architecture/task surfaces", Counter(row["task"] for row in rows.values())),
        (
            "Architecture features in selected modules (overlapping)",
            Counter(feature for row in rows.values() for feature in row["architecture_features_in_model_source"]),
        ),
        (
            "Direct framework imports in selected model/config source files (overlapping)",
            Counter(group for row in rows.values() for group in row["direct_framework_groups"]),
        ),
        (
            "Framework imports in port/config source closures (overlapping)",
            Counter(group for row in rows.values() for group in row["framework_groups"]),
        ),
    ]:
        print(label)
        for k, v in sorted(counts.items()):
            print(f"  {v:3}  {k}")

    if args.require_all and missing:
        print("Missing: " + ", ".join(missing))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
