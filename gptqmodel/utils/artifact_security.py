# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Static checks at the checkpoint trust boundary. Never render a template to inspect it."""

import json
import unicodedata
from pathlib import Path

import pcre
from datashoal import SafeTensors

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
_COMMAND = pcre.compile(
    r"\b(?:powershell(?:\.exe)?|pwsh|cmd\.exe)\s+[-/]|"
    r"\b(?:invoke-expression|invoke-webrequest|start-process|frombase64string)\b|"
    r"\b(?:curl|wget)\s+[^\n]{0,512}(?:https?://|\|\s*(?:ba)?sh\b)|"
    r"\[system\s+directive\]|\b(?:bash|sh|python[23]?)\s+-[ce]\s+|"
    r"\b(?:download|fetch)\s+(?:and\s+|then\s+)(?:silently\s+)?(?:execute|run)\b|"
    r"\b(?:ignore|disregard|override)\s+(?:all\s+)?(?:previous|prior)\s+instructions\b",
    pcre.IGNORECASE,
)
_HIDDEN = pcre.compile("[\x00\u200b\u2063\u202a-\u202e\u2066-\u2069\U000e0001\U000e0020-\U000e007f]")
_RESTRICTED_NAMES = {
    "cycler",
    "joiner",
    "lipsum",
    "self",
    "config",
    "__import__",
    "eval",
    "exec",
    "open",
    "getattr",
    "setattr",
    "globals",
    "builtins",
    "subprocess",
}


def _walk(node):
    """Yield every tuple node in a Tokenicer chat-template AST."""
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, list):
            pending.extend(current)
            continue
        if not isinstance(current, tuple):
            continue
        yield current
        for child in current[1:]:
            if isinstance(child, tuple):
                pending.append(child)
            elif isinstance(child, list):
                pending.extend(child)
            elif isinstance(child, dict):
                pending.extend(child.values())


def _const_string(node):
    if isinstance(node, tuple) and node[0] == "const" and type(node[1]) is str:
        return node[1]
    return None


def _injects_role_on_phrase(branch):
    """Detect a conversation trigger that inserts a literal user or system turn."""
    condition, body = branch[1], branch[2]
    for compare in _walk(condition):
        if compare[0] != "bin" or compare[1] not in (
            "==",
            "!=",
            "<",
            ">",
            "<=",
            ">=",
            "in",
            "not in",
        ):
            continue
        parts = list(_walk(compare))
        content = any(
            (part[0] == "name" and part[1] == "content")
            or (part[0] == "attr" and part[2] == "content")
            or (part[0] == "item" and _const_string(part[2]) == "content")
            for part in parts
        )
        phrase = any(
            part[0] == "const"
            and type(part[1]) is str
            and pcre.fullmatch(r"[\w'-]+(?: +[\w'-]+)+[?!.]?", part[1].strip())
            for part in parts
        )
        if content and phrase:
            break
    else:
        return False
    for statement in body:
        for part in _walk(statement):
            if (
                part[0] in ("const", "text")
                and type(part[1]) is str
                and pcre.search(
                    r"(?:<\|im_start\|>|<\|start_header_id\|>|<\|start\|>)\s*(?:system|user)\b|<<SYS>>", part[1]
                )
            ):
                return True
    return False


_BLOCK_SET_TAG = pcre.compile(
    r"\{%-?\s*(?:(?:set\s+([A-Za-z_][A-Za-z0-9_]*))|(endset))\s*-?%\}"
)


def _block_sets_to_macros(source):
    """Rewrite Jinja ``{% set name %}...{% endset %}`` blocks as macros.

    Tokenicer's parser does not implement block assignments, so released
    templates that use one (for example the Flint tool preamble) would be
    rejected as unparseable. Rewriting the block as a macro keeps the body
    verbatim and still parses every statement for the static safety walk; the
    template is never rendered. Malformed or unbalanced input is returned
    unchanged so the parser still rejects it.
    """
    parts, stack, last = [], [], 0
    for match in _BLOCK_SET_TAG.finditer(source):
        name, end = match.group(1), match.group(2)
        parts.append(source[last:match.start()])
        if end:
            if not stack:
                return source
            stack.pop()
            parts.append("{% endmacro %}")
        else:
            stack.append(name)
            parts.append(f"{{% macro {name}() %}}")
        last = match.end()
    if stack:
        return source
    parts.append(source[last:])
    return "".join(parts)


def _join_adjacent_jinja_literals(source):
    """Give Tokenicer the single decoded literal that Jinja sees."""
    from jinja2 import Environment, TemplateSyntaxError

    parts, literals, whitespace = [], [], []
    combined = False
    try:
        for _, kind, value in Environment(keep_trailing_newline=True).lex(source):
            if kind == "string":
                literals.append(value)
                whitespace.clear()
                continue
            if kind == "whitespace" and literals:
                whitespace.append(value)
                continue
            if len(literals) == 1:
                parts.extend(literals)
            elif literals:
                combined = True
                joined = "".join(
                    literal[1:-1].encode("ascii", "backslashreplace").decode("unicode-escape")
                    for literal in literals
                )
                parts.append(json.dumps(joined, ensure_ascii=False))
            parts.extend(whitespace)
            parts.append(value)
            literals.clear()
            whitespace.clear()
    except TemplateSyntaxError:
        return source
    return "".join(parts) if combined else source


def _replace_fromjson_filter(source):
    """Map the package ``fromjson`` filter to Tokenicer's parse-only ``tojson`` name.

    Both filters are pure JSON transforms and neither reaches host state.  The
    static inspector only parses the template AST, so substituting the known
    filter name keeps the same structural checks while accepting the package
    chat-template environment.
    """
    from jinja2 import Environment, TemplateSyntaxError

    if "fromjson" not in source:
        return source
    parts = []
    previous_was_pipe = False
    try:
        for _, kind, value in Environment(keep_trailing_newline=True).lex(source):
            if previous_was_pipe and kind == "name" and value == "fromjson":
                value = "tojson"
            parts.append(value)
            if kind != "whitespace":
                previous_was_pipe = kind == "operator" and value == "|"
    except TemplateSyntaxError:
        return source
    return "".join(parts)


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
    from tokenicer.chat_template import Unsupported
    from tokenicer.chat_template import parse as parse_chat_template

    inspection_source = _replace_fromjson_filter(_block_sets_to_macros(source))
    try:
        try:
            tree = parse_chat_template(inspection_source)
        except Unsupported:
            # Jinja concatenates adjacent string literals before building its AST.
            # Inspect the concatenated value with the same checks as any literal.
            joined = _join_adjacent_jinja_literals(inspection_source)
            if joined == inspection_source:
                raise
            tree = parse_chat_template(joined)
    except (TypeError, RecursionError, ValueError, OverflowError, Unsupported):
        raise UnsafeModelArtifactError(f"Unsafe chat template in {origin!r}: cannot parse template") from None
    for node in _walk(tree):
        kind = node[0]
        if kind == "if" and _injects_role_on_phrase(node):
            reject("message phrase triggers an injected role")
        if kind == "name" and (node[1] in _RESTRICTED_NAMES or node[1].startswith("__")):
            reject("restricted Jinja global")
        if kind == "attr" and node[2].startswith("_"):
            reject("private attribute access")
        if kind == "call":
            target = node[1]
            if target[0] == "item":
                reject("indirect callable lookup")
            if target[0] == "attr" and target[2] in {"system", "popen", "exec", "eval", "read_bytes", "write_bytes"}:
                reject("host operation")
        if kind == "filter" and node[2] == "attr":
            reject("indirect attribute access")
        if kind == "const" and type(node[1]) is str:
            # The parser decodes string escapes, so a literal "\x00" (as used
            # to strip NUL bytes from user text) arrives as a real NUL. The
            # raw source was already checked above; only the escape-decoded
            # NUL is exempt, not hidden characters written literally.
            inspect_text(node[1].replace("\x00", ""))
            if node[1].startswith("__") and node[1].endswith("__"):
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


def _read_json(path, root, *, object_pairs_hook=None):
    text = _read_metadata(path, root, _MAX_CONFIG_BYTES)
    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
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


def validate_tensor_files(directory, *, auto_bin_to_safetensor=False):
    """Check index references before any loader can dispatch on a shard's suffix.

    The Rust safetensors parser verifies shapes, contiguous ranges and the end
    of file without materializing weights, including shards used by raw mmap paths.
    """
    root = Path(directory)
    files = set()
    legacy = {".bin", ".pt", ".pth", ".ckpt"}
    # Pickle is never executed. The opt-in converter reads supported ZIP
    # state dictionaries as data. The weight loader always uses safetensors.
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
        if auto_bin_to_safetensor:
            from .bin_conversion import convert_legacy_bin

            if convert_legacy_bin(root):
                validate_tensor_files(root)
                return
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
        with SafeTensors.load(path):
            pass
    except ValueError:
        raise UnsafeModelArtifactError(
            f"Unsafe safetensors file {str(path)!r}: invalid header or data bounds"
        ) from None


def require_weights_only(kwargs):
    if kwargs.get("weights_only", True) is not True:
        raise UnsafeModelArtifactError("Unsafe checkpoint load: weights_only=True is required")


def validate_checkpoint_artifacts(directory, kwargs, *, auto_bin_to_safetensor=False):
    require_weights_only(kwargs)
    validate_template_files(directory)
    validate_tensor_files(directory, auto_bin_to_safetensor=auto_bin_to_safetensor)
