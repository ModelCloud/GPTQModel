# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint activation names shared by native ports and standalone decoders."""

import math
from collections.abc import Mapping
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class GELUActivation(nn.GELU):
    def __init__(self, use_gelu_python=False):
        super().__init__()
        self.use_gelu_python = use_gelu_python

    def forward(self, x):
        if self.use_gelu_python:
            return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        return F.gelu(x)


def _tanh_gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))


class NewGELUActivation(nn.Module):
    def forward(self, x):
        return _tanh_gelu(x)


class _AccurateGELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class GELUTanh(nn.Module):
    def __init__(self, use_gelu_tanh_python=False):
        super().__init__()
        self.use_gelu_tanh_python = use_gelu_tanh_python

    def forward(self, x):
        if self.use_gelu_tanh_python:
            return _tanh_gelu(x)
        return F.gelu(x, approximate="tanh")


class _FastGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(x * 0.7978845608 * (1 + 0.044715 * x * x)))


class _ClippedGELU(nn.Module):
    def forward(self, x):
        return F.gelu(x).clamp(-10, 10)


class _QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class _Laplace(nn.Module):
    def forward(self, x, mu=0.707107, sigma=0.282095):
        return 0.5 * (1 + torch.erf((x - mu) / (sigma * math.sqrt(2))))


class _SquaredReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


class _SqrtSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x).sqrt()


class XIELUActivation(nn.Module):
    """Trainable xIELU with checkpoint-compatible parameters and optional CUDA op."""

    def __init__(self, alpha_p_init=0.8, alpha_n_init=0.8, beta=0.5, eps=-1e-6,
                 dtype=torch.bfloat16, with_vector_loads=False):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor([alpha_p_init], dtype=dtype).expm1().log())
        self.alpha_n = nn.Parameter(torch.tensor([alpha_n_init - beta], dtype=dtype).expm1().log())
        self.register_buffer("beta", torch.tensor(beta, dtype=dtype))
        self.register_buffer("eps", torch.tensor(eps, dtype=dtype))
        self._beta_scalar = float(beta)
        self._eps_scalar = float(eps)
        self.with_vector_loads = with_vector_loads
        self._xielu_cuda_obj = None
        try:
            import xielu.ops  # noqa: F401  # Registers the optional torch.classes operator.

            self._xielu_cuda_obj = torch.classes.xielu.XIELU()
        except Exception:
            # Optional extensions may be installed for a different Torch ABI.
            pass

    def forward(self, x):
        if self._xielu_cuda_obj is not None and x.is_cuda and not torch.compiler.is_compiling():
            shape = x.shape
            while x.ndim < 3:
                x = x.unsqueeze(0)
            if x.ndim > 3:
                x = x.reshape(-1, 1, x.size(-1))
            return self._xielu_cuda_obj.forward(
                x, self.alpha_p.to(x.dtype), self.alpha_n.to(x.dtype),
                self._beta_scalar, self._eps_scalar, self.with_vector_loads,
            ).reshape(shape)
        positive = F.softplus(self.alpha_p) * x * x + self.beta * x
        negative = (torch.expm1(torch.minimum(x, self.eps)) - x) * (self.beta + F.softplus(self.alpha_n)) + self.beta * x
        return torch.where(x > 0, positive, negative)


_FACTORIES = {
    "gelu": GELUActivation,
    "gelu_10": _ClippedGELU,
    "gelu_fast": _FastGELU,
    "gelu_new": NewGELUActivation,
    "gelu_python": partial(GELUActivation, use_gelu_python=True),
    "gelu_pytorch_tanh": GELUTanh,
    "gelu_python_tanh": partial(GELUTanh, use_gelu_tanh_python=True),
    "gelu_accurate": _AccurateGELU,
    "hardswish": nn.Hardswish,
    "laplace": _Laplace,
    "leaky_relu": nn.LeakyReLU,
    "linear": nn.Identity,
    "mish": nn.Mish,
    "quick_gelu": _QuickGELU,
    "relu": nn.ReLU,
    "relu2": _SquaredReLU,
    "relu6": nn.ReLU6,
    "sigmoid": nn.Sigmoid,
    "silu": nn.SiLU,
    "sqrtsoftplus": _SqrtSoftplus,
    "swish": nn.SiLU,
    "tanh": nn.Tanh,
    "prelu": nn.PReLU,
    "xielu": XIELUActivation,
}


class _Activations(Mapping):
    """Construct separate modules for every site, including trainable PReLU/xIELU."""

    def __getitem__(self, name):
        return _FACTORIES[name]()

    def __iter__(self):
        return iter(_FACTORIES)

    def __len__(self):
        return len(_FACTORIES)

    def __contains__(self, name):
        return name in _FACTORIES


ACT2FN = _Activations()


def dbrx_activation(spec, *, standalone=False):
    """Bind DBRX FFN options once, without mutating the shared checkpoint config."""
    options = dict(spec or {"name": "silu"})
    name = options.pop("name", None)
    if standalone and name not in {"silu", "gelu", "relu"}:
        raise ValueError(f"Unsupported DBRX expert activation {name!r}")
    if not options:
        return ACT2FN[name]
    # Only bind functional activation options, never parameter or device settings.
    if name == "gelu":
        return nn.GELU(**options)
    if name in {"silu", "relu", "leaky_relu", "relu6", "mish", "hardswish"}:
        return _FACTORIES[name](**options)
    raise ValueError(f"Unsupported DBRX activation options for {name!r}")
