# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for the leaf implementation."""

from gptqmodel_torch.runtime.chat_parsing import response_templates as _impl


globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("__") or name == "__all__"})


def __getattr__(name):
    return getattr(_impl, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_impl)))
