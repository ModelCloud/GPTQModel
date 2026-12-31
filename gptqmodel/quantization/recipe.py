# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Short recipes: strings, and different settings for different parts of a model.

A recipe is a method config, a string such as ``"gptq:int4"`` that names one, or a
:class:`RecipeMix`. A mix lowers to one ordinary config whose ``dynamic`` rules
never depend on the order the parts were written in.
"""

from __future__ import annotations

import copy
import difflib
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple, Union

import pcre

from . import config as _config
from .config import BaseQuantizeConfig


class _Keep:
    """Marks a part that stays exactly as it is stored in the source model."""

    def __repr__(self) -> str:
        return "KEEP"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "KEEP"


KEEP = _Keep()

# -- strings ---------------------------------------------------------------

#: Methods whose codes are plain integers, so ``:int4`` fully names the format.
_INTEGER_METHODS: Dict[str, str] = {
    "gptq": "GPTQConfig",
    "awq": "AWQConfig",
    "rtn": "RTNConfig",
    "qqq": "QQQConfig",
    "admmq": "ADMMQConfig",
    "ostquant": "OstQuantConfig",
    "quantease": "QuantEaseConfig",
    "signround": "SignRoundConfig",
    "tsgo": "TSGOConfig",
    "vqround": "VQRoundConfig",
}

#: Methods that a string can only select with their default format.
_OTHER_METHODS: Dict[str, str] = {
    "bitsandbytes": "BitsAndBytesConfig",
    "aaac": "AAACConfig",
    "affinequant": "AffineQuantConfig",
    "flatquant": "FlatQuantConfig",
    "duquant": "DuQuantConfig",
    "cdquant": "CDQuantConfig",
    "cptc": "CPTCConfig",
    "exl3": "EXL3Config",
    "fitq": "FITQConfig",
    "ftq": "FTQConfig",
    "gguf": "GGUFConfig",
    "kronq": "KronQConfig",
    "squeezellm": "SqueezeLLMConfig",
    "llvq": "LLVQConfig",
    "macaq": "MacaqConfig",
    "mixllm": "MixLLMConfig",
    "mdbf": "MDBFConfig",
    "nf12": "NF12Config",
    "nvfp4": "NVFP4Config",
    "owq": "OWQConfig",
    "quik": "QuikConfig",
    "paro": "ParoConfig",
    "recast": "ReCastConfig",
    "rptq": "RPTQConfig",
    "gptvq": "GPTVQConfig",
    "spqr": "SpQRConfig",
    "slim_llm": "SlimLLMConfig",
    "sinq": "SINQConfig",
    "tetra": "TetraConfig",
    "twla": "TWLAConfig",
    "vptq": "VPTQConfig",
}

_METHODS = {**_INTEGER_METHODS, **_OTHER_METHODS}


def _suggest(name: str, known: Iterable[str]) -> str:
    known = sorted(known)
    close = difflib.get_close_matches(name, known, n=1)
    return (f"did you mean `{close[0]}`? " if close else "") + "Choose from: " + ", ".join(known)


def parse_recipe(text: str) -> Union[BaseQuantizeConfig, _Keep]:
    """Return what a recipe string names.

    ``method``, ``method:int4``, ``exl3:codebook@rate`` and ``gguf:q4_k`` are the
    whole grammar. Every other setting needs the method's config, so the string
    form cannot grow into a second configuration language.
    """

    spec = text.strip().lower()
    if spec == "keep":
        return KEEP
    method, _, encoding = spec.partition(":")
    if method not in _METHODS:
        raise ValueError(f"Unknown method `{method}` in recipe {text!r}; {_suggest(method, _METHODS)}.")
    cls = getattr(_config, _METHODS[method])
    if not encoding:
        if ":" in spec:
            raise ValueError(f"Recipe {text!r} names no format after `:`.")
        return cls()
    if method == "exl3":
        codebook, at, rate = encoding.partition("@")
        try:
            bits = float(rate)
        except ValueError:
            raise ValueError(f"Recipe {text!r} needs a rate, for example `exl3:{codebook}@4`.") from None
        return cls(codebook=codebook, bits=int(bits) if bits.is_integer() else bits)
    if method == "gguf":
        width = pcre.match(r"q(\d+)_", encoding)
        if width is None:
            raise ValueError(f"Recipe {text!r} needs a GGUF type, for example `gguf:q4_k`.")
        return cls(bits=int(width.group(1)), format=encoding)
    width = pcre.match(r"int(\d+)$", encoding)
    if method not in _INTEGER_METHODS or width is None:
        example = f"{method}:int4" if method in _INTEGER_METHODS else method
        raise ValueError(
            f"Recipe {text!r} is not supported; write `{example}`, or pass `{cls.__name__}(...)` "
            "for other settings."
        )
    return cls(bits=int(width.group(1)))


def as_recipe(value: Any, owner: str = "recipe") -> Union[BaseQuantizeConfig, _Keep]:
    """Normalize a string, config or ``KEEP``."""

    if isinstance(value, str):
        return parse_recipe(value)
    if value is KEEP or isinstance(value, BaseQuantizeConfig):
        return value
    raise TypeError(
        f"{owner} must be a string such as 'gptq:int4', a method config, or KEEP; got {type(value).__name__}."
    )


# -- targets ---------------------------------------------------------------

#: Region of a decoder layer -> (enclosing region, path expression, is one module).
_REGIONS: Dict[str, Tuple[Optional[str], str, bool]] = {
    "attn": (None, r"(?:self_attn|cross_attn)\.", False),
    "mlp": (None, r"mlp\.", False),
    # Also the container itself: vLLM and SGLang merge all experts into it.
    "experts": ("mlp", r"experts(?:\.|$)", False),
    "shared_experts": ("mlp", r"shared_experts?\.", False),
    "router": ("mlp", r"router(?:\.|$)", True),
    "lm_head": (None, r"lm_head$", True),
}


def _indices(name: str, value: Any) -> Optional[FrozenSet[int]]:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = (value,)
    result = frozenset(value)
    if not result:
        raise ValueError(f"`{name}` got no indexes.")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in result):
        raise ValueError(f"`{name}` takes indexes from 0, got {sorted(result, key=repr)}.")
    return result


def _within(inner: Optional[FrozenSet], outer: Optional[FrozenSet]) -> bool:
    return outer is None or (inner is not None and inner <= outer)


def _apart(left: Optional[FrozenSet], right: Optional[FrozenSet]) -> bool:
    return left is not None and right is not None and not left & right


class _Step:
    """A target step that also starts a target: ``T.layers(...)`` and ``target.layers(...)``."""

    def __init__(self, function: Callable):
        self.function = function
        self.__doc__ = function.__doc__

    def __get__(self, instance, owner):
        return self.function.__get__(owner() if instance is None else instance, owner)


@dataclass(frozen=True)
class DynamicModuleTargeting:
    """Selects modules from the outside in, like a module path.

    ``T.layers([30]).experts([3]).proj("down")`` is ``layers.30.mlp.experts.3.down``.
    Stop at any step to select everything below it. ``path`` selects one module.
    """

    path: Optional[str] = None
    layer_ids: Optional[FrozenSet[int]] = field(default=None, repr=False)
    region: Optional[str] = field(default=None, repr=False)
    expert_ids: Optional[FrozenSet[int]] = field(default=None, repr=False)
    projections: Optional[FrozenSet[str]] = field(default=None, repr=False)

    def _extend(self, step: str, **changes) -> "DynamicModuleTargeting":
        if self.path is not None:
            raise ValueError(f"`.{step}()` cannot follow an exact path.")
        if self.projections is not None:
            raise ValueError(f"`.{step}()` must come before `.proj()`; targets follow the module tree.")
        return replace(self, **changes)

    def _enter(self, region: str, **changes) -> "DynamicModuleTargeting":
        if self.region is not None and _REGIONS[region][0] != self.region:
            raise ValueError(f"`.{region}()` is not inside `.{self.region}()`.")
        return self._extend(region, region=region, **changes)

    @_Step
    def layers(self, ids) -> "DynamicModuleTargeting":
        """Select layers by zero-based index: a number, a list or a range."""
        if self.region is not None:
            raise ValueError(f"`.layers()` must come before `.{self.region}()`; targets follow the module tree.")
        return self._extend("layers", layer_ids=_indices("layers", ids))

    @_Step
    def attn(self) -> "DynamicModuleTargeting":
        """Select self- and cross-attention."""
        return self._enter("attn")

    @_Step
    def mlp(self) -> "DynamicModuleTargeting":
        """Select the feed-forward block, including any experts in it."""
        return self._enter("mlp")

    @_Step
    def experts(self, ids=None) -> "DynamicModuleTargeting":
        """Select routed experts, all of them unless indexes are given."""
        return self._enter("experts", expert_ids=_indices("experts", ids))

    @_Step
    def shared_experts(self) -> "DynamicModuleTargeting":
        """Select the shared experts."""
        return self._enter("shared_experts")

    @_Step
    def router(self) -> "DynamicModuleTargeting":
        """Select the expert router."""
        return self._enter("router")

    @_Step
    def lm_head(self) -> "DynamicModuleTargeting":
        """Select the output head."""
        if self.layer_ids is not None:
            raise ValueError("`.lm_head()` is not inside `.layers()`.")
        return self._enter("lm_head")

    @_Step
    def proj(self, *names: str) -> "DynamicModuleTargeting":
        """Select projections by name: ``q``, ``k``, ``v``, ``out``, ``gate``, ``up``, ``down``."""
        if self.region is not None and _REGIONS[self.region][2]:
            raise ValueError(f"`.{self.region}()` is one module and has no projections.")
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("`.proj()` needs at least one projection name.")
        return self._extend("proj", projections=frozenset(names))

    def __str__(self) -> str:
        if self.path is not None:
            return self.path
        steps = []
        if self.layer_ids is not None:
            steps.append(f"layers {_ranges(self.layer_ids)}")
        if self.region is not None:
            steps.append(self.region + ("" if self.expert_ids is None else f" {_ranges(self.expert_ids)}"))
        if self.projections is not None:
            steps.append("/".join(sorted(self.projections)))
        return " > ".join(steps) or "(everything)"

    # The three questions a mix asks about targets.

    def expression(self, *, named: bool = False) -> str:
        """Return the anchored pattern that matches this target's module paths.

        ``named`` keeps the ``layer`` and ``expert`` groups that ``check`` reads.
        """

        if self.path is not None:
            return pcre.escape(self.path) + "$"
        any_path = r"(?:.*\.)?"
        text = any_path
        if self.layer_ids is not None:
            text += rf"layers\.(?P<layer>{'|'.join(map(str, sorted(self.layer_ids)))})\." + any_path
        chain, region = [], self.region
        while region is not None:
            chain.insert(0, region)
            region = _REGIONS[region][0]
        for name in chain:
            expression = _REGIONS[name][1]
            if name == "experts" and self.expert_ids is not None:
                expression = rf"experts\.(?P<expert>{'|'.join(map(str, sorted(self.expert_ids)))})\."
            text += expression + ("" if _REGIONS[name][2] else any_path)
        if self.projections is not None:
            text += rf"(?:{'|'.join(pcre.escape(name) for name in sorted(self.projections))})$"
        return text if named else text.replace("(?P<layer>", "(?:").replace("(?P<expert>", "(?:")

    def inside(self, other: "DynamicModuleTargeting") -> bool:
        """Return whether every module of this target belongs to ``other``."""

        if self.path is not None:
            return self.path == other.path or (
                other.path is None and pcre.match(other.expression(), self.path) is not None
            )
        if other.path is not None:
            return False
        region = self.region
        while region is not None and region != other.region:
            region = _REGIONS[region][0]
        return (
            (other.region is None or region == other.region)
            and _within(self.layer_ids, other.layer_ids)
            and (other.expert_ids is None or _within(self.expert_ids, other.expert_ids))
            and _within(self.projections, other.projections)
        )

    def overlaps(self, other: "DynamicModuleTargeting") -> bool:
        """Return whether one module could belong to both targets."""

        if self.path is not None or other.path is not None:
            return self.inside(other) or other.inside(self)
        for left, right in ((self, other), (other, self)):
            if left.region is not None and _REGIONS[left.region][2] and right.projections is not None:
                return False
            if left.region == "lm_head" and right.layer_ids is not None:
                return False
        nested = replace(self, layer_ids=None, expert_ids=None, projections=None), replace(
            other, layer_ids=None, expert_ids=None, projections=None
        )
        return (
            (nested[0].inside(nested[1]) or nested[1].inside(nested[0]))
            and not _apart(self.layer_ids, other.layer_ids)
            and not _apart(self.expert_ids, other.expert_ids)
            and not _apart(self.projections, other.projections)
        )


T = DynamicModuleTargeting

#: Part names a mix accepts as keywords.
_PARTS: Dict[str, DynamicModuleTargeting] = {
    "attn": T.attn(),
    "attn_out": T.attn().proj("out"),
    "mlp": T.mlp(),
    "experts": T.experts(),
    "shared_experts": T.shared_experts(),
    "router": T.router(),
    "lm_head": T.lm_head(),
}


def _ranges(ids: Iterable[int]) -> str:
    """Return ``0-2, 5`` for ``{0, 1, 2, 5}``."""

    ids, out = sorted(ids), []
    start = last = ids[0]
    for item in [*ids[1:], None]:
        if item is not None and item == last + 1:
            last = item
            continue
        out.append(str(start) if start == last else f"{start}-{last}")
        start = last = item
    return ", ".join(out)


# -- mixes -----------------------------------------------------------------

#: Settings that a config applies to one module at a time. Everything else
#: belongs to the run and must agree between the parts of a mix.
_MODULE_SETTINGS = frozenset({
    "bits", "group_size", "sym", "desc_act", "act_group_aware", "static_groups",
    "damp_percent", "damp_auto_increment", "mse", "fallback", "hessian", "smoother",
    "gptaq", "foem", "g2ptq", "iterative", "jointq", "magr", "astro", "osaq", "qronos", "rescomp", "gsq",
    "codebook", "solver", "scale_solver", "out_scales",
    "activation_bits",
})
#: Settings that ``dynamic`` can switch off for one module with ``None``.
_REMOVABLE_SETTINGS = frozenset({"gsq", "iterative", "jointq", "magr", "astro", "osaq", "qronos"})
#: Filled in differently for every instance, so never a disagreement.
_INSTANCE_FIELDS = frozenset({"offload_to_disk_path", "_offload_temp_dir"})

_OVERRIDE, _LAYER_PART, _KEPT_PART, _LAYER, _PART = range(5)


@dataclass(frozen=True)
class _Rule:
    level: int
    target: DynamicModuleTargeting
    recipe: Union[BaseQuantizeConfig, _Keep]


def _same(left, right) -> bool:
    if left is KEEP or right is KEEP:
        return left is right
    return type(left) is type(right) and not _differences(left, right)


def _differences(base: BaseQuantizeConfig, other: BaseQuantizeConfig) -> Dict[str, Any]:
    return {
        item.name: getattr(other, item.name)
        for item in fields(other)
        if item.name not in _INSTANCE_FIELDS and getattr(base, item.name) != getattr(other, item.name)
    }


def _follows_from_bits(recipe: BaseQuantizeConfig) -> bool:
    """Return whether the format is the one the config picks for its bit width."""

    return type(recipe)(bits=recipe.bits).format == recipe.format


def _named_parts(parts: Dict[str, Any]) -> Dict[str, Union[BaseQuantizeConfig, _Keep]]:
    unknown = sorted(set(parts) - set(_PARTS))
    if unknown:
        raise TypeError(f"RecipeMix: unknown part `{unknown[0]}`; {_suggest(unknown[0], _PARTS)}.")
    return {name: as_recipe(value, f"`{name}`") for name, value in parts.items()}


class RecipeMix:
    """One recipe for the model, with others for named parts, layers or modules.

    ::

        RecipeMix("exl3:mcg@4", experts="exl3:q4nx@2.5", router=KEEP)

    The more specific setting wins: ``override``, then ``layers``, then a named
    part, then the base. Within one level the inner target wins. The order of
    the calls never matters. A mix is immutable; each call returns a new one.
    """

    def __init__(self, base: Union[str, BaseQuantizeConfig], /, **parts):
        base = as_recipe(base, "The base recipe")
        if base is KEEP:
            raise ValueError("RecipeMix: the base recipe must quantize; use KEEP for individual parts.")
        if getattr(base, "dynamic", None):
            raise ValueError("RecipeMix: the base config already has `dynamic` rules; write them as parts instead.")
        self._base = base
        self._rules: Tuple[_Rule, ...] = ()
        for name, recipe in _named_parts(parts).items():
            self._add(_KEPT_PART if recipe is KEEP else _PART, _PARTS[name], recipe)

    def _add(self, level: int, target: DynamicModuleTargeting, recipe) -> None:
        rule = _Rule(level, target, recipe)
        if recipe is not KEEP:
            self._settings(rule)
        for other in self._rules:
            kept = next((item for item in (rule, other) if item.recipe is KEEP and item.level != _OVERRIDE), None)
            override = next((item for item in (rule, other) if item.level == _OVERRIDE), None)
            if kept and override and override.recipe is not KEEP and kept.target.overlaps(override.target):
                raise ValueError(
                    f"RecipeMix: the override for `{override.target}` reaches `{kept.target}`, which is set to KEEP. "
                    "Use a narrower target, or `.layers(...)`, which leaves KEEP parts alone."
                )
            peers = {level, other.level} <= {_KEPT_PART, _PART} or level == other.level
            if not peers or not target.overlaps(other.target) or _same(recipe, other.recipe):
                continue
            if target.inside(other.target) != other.target.inside(target):
                continue  # One is strictly inside the other, so the inner one wins.
            raise ValueError(f"RecipeMix: `{other.target}` and `{target}` overlap and disagree.")
        self._rules = (*self._rules, rule)

    def _with(self, *rules: Tuple[int, DynamicModuleTargeting, Any]) -> "RecipeMix":
        result = copy.copy(self)
        for rule in rules:
            result._add(*rule)
        return result

    def layers(self, ids, recipe=None, /, **parts) -> "RecipeMix":
        """Use another recipe in some layers, for all of the layer or for named parts.

        A recipe for whole layers leaves parts set to ``KEEP`` alone.
        """

        within = T.layers(ids)
        rules: List[Tuple[int, DynamicModuleTargeting, Any]] = []
        if recipe is not None:
            rules.append((_LAYER, within, as_recipe(recipe, "The layer recipe")))
        for name, value in _named_parts(parts).items():
            if name == "lm_head":
                raise ValueError("RecipeMix: `lm_head` is not inside a layer.")
            rules.append((_LAYER_PART, replace(_PARTS[name], layer_ids=within.layer_ids), value))
        if not rules:
            raise ValueError("RecipeMix.layers: give a recipe, or at least one part.")
        return self._with(*rules)

    def override(self, target: DynamicModuleTargeting, recipe) -> "RecipeMix":
        """Use another recipe for one target. It beats every other setting except ``KEEP``."""

        if not isinstance(target, DynamicModuleTargeting):
            raise TypeError("RecipeMix.override: the target must be built with `T`, for example `T.layers([3])`.")
        if target == T():
            raise ValueError("RecipeMix.override: the target selects everything; change the base recipe instead.")
        return self._with((_OVERRIDE, target, as_recipe(recipe, "The override recipe")))

    def _settings(self, rule: _Rule) -> Dict[str, Any]:
        """Return the per-module settings that turn the base into ``rule.recipe``."""

        base, recipe = self._base, rule.recipe
        if type(recipe) is not type(base):
            raise ValueError(
                f"RecipeMix: `{rule.target}` uses {type(recipe).__name__}, but the base uses "
                f"{type(base).__name__}. One run quantizes with one method."
            )
        if getattr(recipe, "dynamic", None):
            raise ValueError(f"RecipeMix: the recipe for `{rule.target}` has its own `dynamic` rules.")
        changed = _differences(base, recipe)
        if "smoother" in changed:
            # Both are derived from `smoother`.
            changed.pop("smooth", None)
            changed.pop("preprocessors", None)
        if "format" in changed and _follows_from_bits(base) and _follows_from_bits(recipe):
            changed.pop("format")
        for name in changed:
            if name not in _MODULE_SETTINGS:
                raise ValueError(
                    f"RecipeMix: `{name}` applies to the whole run; set it on the base recipe, not on `{rule.target}`."
                )
            if changed[name] is None and name not in _REMOVABLE_SETTINGS:
                raise ValueError(f"RecipeMix: `{name}` of the base cannot be switched off for `{rule.target}`.")
        if "head_bits" in {item.name for item in fields(recipe)} and rule.target.region == "lm_head":
            changed["head_bits"] = recipe.bits
        return changed

    def _ordered(self) -> List[_Rule]:
        """Return the rules so that the first match is the most specific one."""

        ordered: List[_Rule] = []
        for rule in self._rules:
            index = len(ordered)
            for position, other in enumerate(ordered):
                if other.level > rule.level or (other.level == rule.level and rule.target.inside(other.target)):
                    index = position
                    break
            ordered.insert(index, rule)
        # `_KEPT_PART` sits above whole layers, but a narrower named part still wins inside it.
        for position, kept in enumerate(list(ordered)):
            if kept.level != _KEPT_PART:
                continue
            inner = [rule for rule in ordered if rule.level == _PART and rule.target.inside(kept.target)]
            for rule in inner:
                ordered.remove(rule)
                # A whole-layer recipe still beats the part it moved ahead of.
                layered = [
                    _Rule(_LAYER, replace(rule.target, layer_ids=layer.target.layer_ids), layer.recipe)
                    for layer in ordered
                    if layer.level == _LAYER
                ]
                index = ordered.index(kept)
                ordered[index:index] = [*layered, rule]
        return ordered

    def lower(self) -> BaseQuantizeConfig:
        """Return the ordinary config this mix stands for."""

        result = copy.deepcopy(self._base)
        rules: Dict[str, Dict[str, Any]] = {}
        ordered = self._ordered()
        for position, rule in enumerate(ordered):
            if rule.target.region == "lm_head":
                result.lm_head = rule.recipe is not KEEP
                if rule.recipe is KEEP:
                    continue
            expression = rule.target.expression()
            if rule.recipe is not KEEP:
                rules["+:" + expression] = copy.deepcopy(self._settings(rule))
                continue
            # The config applies exclusions before all other rules, so an
            # exclusion has to leave out the settings that take precedence.
            stronger = [
                other.target.expression()
                for other in ordered[:position]
                if other.recipe is not KEEP and other.target.overlaps(rule.target)
            ]
            rules["-:" + (f"(?!{'|'.join(stronger)})" if stronger else "") + expression] = {}
        result.dynamic = rules or None
        result.__post_init__()
        return result

    def check(self, modules: Iterable[str]) -> Dict[str, int]:
        """Return how many of ``modules`` each target matches; fail if one matches none."""

        modules = list(modules)
        counts: Dict[str, int] = {}
        for rule in self._rules:
            target = rule.target
            matches = [found for found in (pcre.match(target.expression(named=True), name) for name in modules) if found]
            if not matches:
                raise ValueError(f"RecipeMix: `{target}` matches no module of this model.")
            for ids, group, label in ((target.layer_ids, "layer", "layers"), (target.expert_ids, "expert", "experts")):
                missing = set(ids or ()) - {int(found.group(group)) for found in matches if ids}
                if missing:
                    raise ValueError(
                        f"RecipeMix: `{target}` names {label} {_ranges(missing)}, which match no module of this model."
                    )
            counts[str(target)] = len(matches)
        return counts

    def describe(self) -> List[Tuple[str, str]]:
        """Return ``(target, recipe)`` rows, the most specific first and the base last."""

        rows = [(str(rule.target), describe_recipe(rule.recipe)) for rule in self._ordered()]
        return [*rows, ("(everything else)", describe_recipe(self._base))]


def describe_recipe(recipe: Union[BaseQuantizeConfig, _Keep]) -> str:
    """Return a one-line summary: the method, the format and what differs from its defaults."""

    if recipe is KEEP:
        return "keep"
    name = type(recipe).__name__.removesuffix("Config").lower()
    codebook = getattr(recipe, "codebook", None)
    words = [name, codebook if isinstance(codebook, str) else "", f"{recipe.bits} bit"]
    if isinstance(recipe.group_size, int) and recipe.group_size > 0:
        words.append(f"group {recipe.group_size}")
    skipped = {"bits", "group_size", "codebook", "dynamic", "head_bits"}
    try:
        defaults = type(recipe)(bits=recipe.bits)
    except (TypeError, ValueError):
        defaults = type(recipe)()
    changed = [f"{key}={value}" for key, value in _differences(defaults, recipe).items() if key not in skipped]
    return " ".join(word for word in words if word) + (f" ({', '.join(changed)})" if changed else "")
