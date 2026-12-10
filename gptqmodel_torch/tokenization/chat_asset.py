# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Render explicit local chat templates independently of the tokenizer backend."""

import json
import re
from datetime import datetime
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path


def _template_data(value):
    kind = type(value)
    if value is None or kind in (str, bool, int, float):
        return value
    if kind in (list, tuple):
        return [_template_data(item) for item in value]
    if kind is dict and all(type(key) is str for key in value):
        return {key: _template_data(item) for key, item in value.items()}
    raise TypeError("Tokenicer chat templates accept only JSON-like data")


@lru_cache(maxsize=1)
def _environment():
    try:
        from jinja2 import TemplateError, nodes
        from jinja2.ext import Extension, loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment, SecurityError
        from jinja2.utils import Namespace
    except ModuleNotFoundError as exc:
        if exc.name == "jinja2":
            raise ImportError("Install Tokenicer with the chat extra to render local chat templates") from exc
        raise

    release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+.*)?", version("Jinja2"))
    if release is None or tuple(map(int, release.groups())) < (3, 1, 6):
        raise ImportError("Tokenicer chat templates require Jinja2>=3.1.6")

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("render_body"), [], [], body).set_lineno(lineno)

        def render_body(self, caller):
            return caller()

    class PublicNamespace(Namespace):
        def __setitem__(self, key, value):
            if key.startswith("_"):
                raise SecurityError("Tokenicer chat namespace attributes must be public")
            super().__setitem__(key, value)

    def namespace(*args, **fields):
        state = PublicNamespace()
        for key, value in dict(*args, **fields).items():
            state[key] = value
        return state

    def raise_exception(message):
        raise TemplateError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.globals.update(
        namespace=namespace,
        raise_exception=raise_exception,
        strftime_now=lambda fmt: datetime.now().strftime(fmt),
    )
    env.filters["tojson"] = tojson
    return env


class _ChatTemplate:
    def __init__(self, template):
        self._template = template

    def render(self, messages, *, add_generation_prompt=False, tools=None, documents=None, **variables):
        """Render a conversation and optional template variables as a prompt string."""
        if type(messages) not in (list, tuple) or any(type(message) is not dict for message in messages):
            raise TypeError("Tokenicer expects a conversation of message dictionaries")
        context = dict(
            messages=messages, add_generation_prompt=add_generation_prompt, tools=tools, documents=documents, **variables,
        )
        return self._template.render(_template_data(context))


def load_chat_template(template_file):
    """Compile an explicit local .jinja template for repeated text rendering."""
    path = Path(template_file)
    if path.suffix != ".jinja" or not path.is_file():
        raise ValueError("Tokenicer: expected an explicit local .jinja chat template file")
    return _ChatTemplate(_environment().from_string(path.read_text(encoding="utf-8")))
