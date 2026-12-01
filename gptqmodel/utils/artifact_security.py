# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Static checks at the checkpoint trust boundary. Never render a template to inspect it."""

import json
import re
import unicodedata
from pathlib import Path

from jinja2 import TemplateError, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from safetensors import SafetensorError, safe_open

from .checkpoint_paths import assert_source_read_allowed, validate_relative_checkpoint_path


# Scratch written next to a checkpoint by the loader's key-remap copy fallback
# (``gptqmodel.utils.model``). A killed or concurrent load can leave a partial
# copy behind; it is never checkpoint content unless an index names it (#5584).
REMAP_SCRATCH_PREFIX = "gptqmodel-key-remap-"


class UnsafeModelArtifactError(ValueError):
    """The selected checkpoint failed a security check. Abort the load."""


MAX_TEMPLATE_BYTES = 1024 * 1024
_MAX_CONFIG_BYTES = 64 * 1024 * 1024
# Match execution instructions in prompt text as well as host operations in Jinja.
_COMMAND = re.compile(
    r"\b(?:powershell(?:\.exe)?|pwsh|cmd\.exe)\s+[-/]|"
    r"\b(?:invoke-expression|invoke-webrequest|start-process|frombase64string)\b|"
    r"\b(?:curl|wget)\s+[^\n]{0,512}(?:https?://|\|\s*(?:ba)?sh\b)|"
    r"\[system\s+directive\]|\b(?:bash|sh|python[23]?)\s+-[ce]\s+|"
    r"\b(?:download|fetch)\s+(?:and\s+|then\s+)(?:silently\s+)?(?:execute|run)\b|"
    r"\b(?:ignore|disregard|override)\s+(?:all\s+)?(?:previous|prior)\s+instructions\b",
    re.IGNORECASE,
)
_HIDDEN = re.compile("[\x00\u200b\u2063\u202a-\u202e\u2066-\u2069\U000e0001\U000e0020-\U000e007f]")
_RESTRICTED_NAMES = {"cycler", "joiner", "lipsum", "self", "config", "__import__", "eval", "exec",
                    "open", "getattr", "setattr", "globals", "builtins", "subprocess"}


class _GenerationBlock(Extension):
    """Recognize Transformers' generation markers during parsing only."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True))


_PARSE_ENV = ImmutableSandboxedEnvironment(extensions=[_GenerationBlock, "jinja2.ext.loopcontrols", "jinja2.ext.do"])


def _walk(node):
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(current.iter_child_nodes())


def _injects_role_on_phrase(branch):
    """Detect a conversation trigger that inserts a literal user or system turn."""
    for compare in _walk(branch.test):
        if not isinstance(compare, nodes.Compare):
            continue
        parts = list(_walk(compare))
        content = any(
            (isinstance(part, nodes.Name) and part.name == "content")
            or (isinstance(part, nodes.Getattr) and part.attr == "content")
            or (isinstance(part, nodes.Getitem) and isinstance(part.arg, nodes.Const) and part.arg.value == "content")
            for part in parts
        )
        phrase = any(isinstance(part, nodes.Const) and isinstance(part.value, str)
                     and re.fullmatch(r"[\w'-]+(?: +[\w'-]+)+[?!.]?", part.value.strip()) for part in parts)
        if content and phrase:
            break
    else:
        return False
    for statement in branch.body:
        for part in _walk(statement):
            if isinstance(part, nodes.Const) and isinstance(part.value, str):
                literal = part.value
            elif isinstance(part, nodes.TemplateData):
                literal = part.data
            else:
                continue
            if re.search(r"(?:<\|im_start\|>|<\|start_header_id\|>|<\|start\|>)\s*(?:system|user)\b|<<SYS>>", literal):
                return True
    return False


def _inspect_template(source, origin):
    def reject(reason):
        raise UnsafeModelArtifactError(f"Unsafe chat template in {origin!r}: {reason}")

    if len(source) > MAX_TEMPLATE_BYTES or len(source.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        reject("template exceeds the inspection limit")

    def inspect_text(value):
        text = unicodedata.normalize("NFKC", value)
        if _HIDDEN.search(text):
            reject("hidden control characters")
        if _COMMAND.search(text):
            reject("embedded command or instruction override")

    inspect_text(source)
    try:
        tree = _PARSE_ENV.parse(source)
    except (TemplateError, RecursionError, ValueError, OverflowError):
        raise UnsafeModelArtifactError(f"Unsafe chat template in {origin!r}: cannot parse template") from None
    for node in _walk(tree):
        if isinstance(node, nodes.If) and _injects_role_on_phrase(node):
            reject("message phrase triggers an injected role")
        if isinstance(node, (nodes.Include, nodes.Extends, nodes.Import, nodes.FromImport)):
            reject("external template reference")
        if isinstance(node, nodes.Name) and (node.name in _RESTRICTED_NAMES or node.name.startswith("__")):
            reject("restricted Jinja global")
        if isinstance(node, nodes.Getattr) and node.attr.startswith("_"):
            reject("private attribute access")
        if isinstance(node, nodes.Call) and isinstance(node.node, nodes.Getitem):
            reject("indirect callable lookup")
        if isinstance(node, nodes.Call) and isinstance(node.node, nodes.Getattr):
            if node.node.attr in {"system", "popen", "exec", "eval", "read_bytes", "write_bytes"}:
                reject("host operation")
        if isinstance(node, nodes.Filter) and node.name == "attr":
            reject("indirect attribute access")
        if isinstance(node, nodes.Const) and isinstance(node.value, str):
            inspect_text(node.value)
            if node.value.startswith("__") and node.value.endswith("__"):
                reject("private attribute name")


def validate_chat_template(value, origin):
    """Accept a single source, HF named templates or the legacy name/template list."""
    if value is None:
        return
    if isinstance(value, str):
        _inspect_template(value, origin)
        return
    if isinstance(value, dict):
        sources = value.values()
    elif isinstance(value, list):
        sources = (entry.get("template") if isinstance(entry, dict) else None for entry in value)
    else:
        raise UnsafeModelArtifactError(f"Unsafe chat template in {origin!r}: unexpected template type")
    for source in sources:
        if not isinstance(source, str):
            raise UnsafeModelArtifactError(f"Unsafe chat template in {origin!r}: expected a named template string")
        _inspect_template(source, origin)


def _read_metadata(path, root, limit):
    assert_source_read_allowed(str(root), str(path))
    if not path.is_file() or path.stat().st_size > limit:
        raise UnsafeModelArtifactError(f"Unsafe checkpoint metadata in {str(path)!r}: expected a bounded regular file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise UnsafeModelArtifactError(f"Unsafe checkpoint metadata in {str(path)!r}: size exceeds limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise UnsafeModelArtifactError(f"Unsafe checkpoint metadata in {str(path)!r}: invalid UTF-8") from None


def _read_json(path, root):
    text = _read_metadata(path, root, _MAX_CONFIG_BYTES)
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        raise UnsafeModelArtifactError(f"Unsafe checkpoint metadata in {str(path)!r}: invalid JSON") from None


def validate_template_files(directory):
    root = Path(directory)
    for path in (root / "chat_template.jinja", *(root / "additional_chat_templates").glob("*.jinja")):
        if path.exists() or path.is_symlink():
            validate_chat_template(_read_metadata(path, root, MAX_TEMPLATE_BYTES), str(path))
    for name in ("chat_template.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json"):
        path = root / name
        if not (path.exists() or path.is_symlink()):
            continue
        settings = _read_json(path, root)
        if name == "chat_template.json":
            value = settings.get("chat_template", settings) if isinstance(settings, dict) else settings
            validate_chat_template(value, str(path))
        elif isinstance(settings, dict):
            validate_chat_template(settings.get("chat_template"), str(path))


def validate_tensor_files(directory):
    """Check index references before any loader can dispatch on a shard's suffix.

    The Rust safetensors parser verifies shapes, contiguous ranges and the end
    of file without materializing weights, including shards used by raw mmap paths.
    """
    root = Path(directory)
    files = set()
    legacy = {".bin", ".pt", ".pth", ".ckpt"}
    # Pickle weights are never read: a checkpoint whose only tensor source is
    # pickle is refused (convert it to safetensors first). Pickle files next to
    # safetensors weights are ignored, because every GPT-QModel reader and
    # Transformers' default load the safetensors files.
    pickle_sources = []
    for path in root.iterdir():
        if path.suffix == ".safetensors" and not path.name.startswith(REMAP_SCRATCH_PREFIX):
            files.add(path)
        if path.suffix in legacy:
            pickle_sources.append(path)
        if ".index" not in path.suffixes or path.suffix != ".json":
            continue
        safe_index = ".safetensors" in path.suffixes
        if not safe_index and not legacy.intersection(path.suffixes):
            continue
        index = _read_json(path, root)
        weights = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weights, dict) or not all(isinstance(v, str) for v in weights.values()):
            raise UnsafeModelArtifactError(f"Unsafe checkpoint index {str(path)!r}: invalid weight_map")
        for shard in set(weights.values()):
            validate_relative_checkpoint_path(shard, kind="checkpoint shard")
            target = root / shard
            if target.suffix == ".safetensors":
                files.add(target)
            elif safe_index or target.suffix not in legacy:
                raise UnsafeModelArtifactError(f"Unsafe checkpoint shard in {str(path)!r}: unexpected file format")
            else:
                pickle_sources.append(target)
            assert_source_read_allowed(str(root), str(target), kind="checkpoint shard")
    if pickle_sources and not files:
        raise UnsafeModelArtifactError(
            f"Unsafe checkpoint {str(root)!r}: its weights are pickle files "
            f"({', '.join(sorted({p.name for p in pickle_sources})[:4])}). GPT-QModel does not load pickle "
            "checkpoints; convert the checkpoint to safetensors first."
        )
    for path in sorted(files):
        validate_safetensors_file(root, path)


def validate_safetensors_file(root, path):
    path = Path(path)
    assert_source_read_allowed(str(root), str(path), kind="safetensors file")
    if not path.is_file():
        raise UnsafeModelArtifactError(f"Unsafe safetensors file {str(path)!r}: expected a regular file")
    try:
        with safe_open(str(path), framework="pt", device="cpu", backend="pread"):
            pass
    except SafetensorError:
        raise UnsafeModelArtifactError(f"Unsafe safetensors file {str(path)!r}: invalid header or data bounds") from None


def require_weights_only(kwargs):
    if kwargs.get("weights_only", True) is not True:
        raise UnsafeModelArtifactError("Unsafe checkpoint load: weights_only=True is required")


def validate_checkpoint_artifacts(directory, kwargs):
    require_weights_only(kwargs)
    validate_template_files(directory)
    validate_tensor_files(directory)
