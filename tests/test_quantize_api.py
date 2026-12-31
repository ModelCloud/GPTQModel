# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""``Quantize``, recipe strings and ``RecipeMix``, down to the bits of saved modules."""

import contextlib
import itertools

import pytest
import torch

from gptqmodel import (
    BACKEND,
    KEEP,
    AWQConfig,
    CalibrationConfig,
    CheckpointConfig,
    EXL3Config,
    GGUFConfig,
    GPTQConfig,
    GPTQModel,
    LDLQSolverConfig,
    PlacementConfig,
    Quantize,
    RecipeMix,
    RTNConfig,
    T,
)
from gptqmodel.looper.exllamav3_processor import clone_exllamav3_config_for_module
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.recipe import _METHODS, parse_recipe
from tests.tiny_tokenizer import write_tiny_tokenizer


LAYERS, EXPERTS = 3, 4
PROJECTIONS = ("gate", "up", "down")
MODULES = [
    *(f"model.layers.{i}.self_attn.{p}" for i in range(LAYERS) for p in ("q", "k", "v", "out")),
    *(f"model.layers.{i}.mlp.router" for i in range(LAYERS)),
    *(f"model.layers.{i}.mlp.experts.{e}.{p}" for i in range(LAYERS) for e in range(EXPERTS) for p in PROJECTIONS),
    *(f"model.layers.{i}.mlp.shared_experts.{p}" for i in range(LAYERS) for p in PROJECTIONS),
    "lm_head",
]
ROWS = [
    {"input_ids": [(i * 7 + j * 3) % 100 + 4 for j in range(48)], "attention_mask": [1] * 48} for i in range(8)
]
CPU = {"placement": PlacementConfig(device="cpu"), "backend": BACKEND.TORCH}


def _bits(mix, name):
    """Return the bits the engine resolves for one module, or ``None`` when it is skipped."""

    config = mix.lower()
    if name == "lm_head" and not config.lm_head:
        return None
    resolved = config.resolve_module_config(name)
    return None if resolved.excluded else resolved.get("bits", config.bits)


# -- strings ---------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("gptq:int4", GPTQConfig(bits=4)),
    ("gptq", GPTQConfig()),
    ("GPTQ:INT8", GPTQConfig(bits=8)),
    ("awq:int4", AWQConfig(bits=4)),
    ("rtn:int4", RTNConfig(bits=4)),
    ("exl3:mcg@4", EXL3Config(bits=4, codebook="mcg")),
    ("exl3:q4nx@2.5", EXL3Config(bits=2.5, codebook="q4nx")),
    ("gguf:q4_k_m", GGUFConfig(bits=4, format="q4_k_m")),
])
def test_a_string_names_the_same_config(text, expected):
    recipe = parse_recipe(text)
    assert type(recipe) is type(expected)
    assert recipe.to_dict()["bits"] == expected.to_dict()["bits"]
    assert (recipe.format, recipe.group_size) == (expected.format, expected.group_size)
    assert getattr(recipe, "codebook", None) == getattr(expected, "codebook", None)


@pytest.mark.parametrize("method", sorted(_METHODS))
def test_every_method_name_builds_its_default_config(method):
    assert type(parse_recipe(method)).__name__ == _METHODS[method]


@pytest.mark.parametrize("text, message", [
    ("gptqq:int4", "did you mean `gptq`"),
    ("gptq:4", "write `gptq:int4`"),
    ("gptq:", "no format"),
    ("nf12:int4", r"NF12Config\(...\)"),
    ("exl3:q4nx", "exl3:q4nx@4"),
    ("exl3:mcg@2.5", "not an integer trellis width"),
    ("gguf:k", "gguf:q4_k"),
])
def test_a_bad_string_says_what_to_write(text, message):
    with pytest.raises(ValueError, match=message):
        parse_recipe(text)


# -- targets ---------------------------------------------------------------


TARGETS = [
    T(), T.attn(), T.mlp(), T.experts(), T.experts([1, 2]), T.shared_experts(), T.router(), T.lm_head(),
    T.proj("down"), T.attn().proj("out"), T.mlp().proj("down", "up"), T.experts([1]).proj("down"),
    T.layers([1]), T.layers(range(0, 2)), T.layers(1).attn(), T.layers([0, 1]).experts([1, 2]).proj("up"),
    T.layers([2]).router(), T(path="model.layers.1.self_attn.q"),
]


def _selected(target):
    import pcre

    return {name for name in MODULES if pcre.match(target.expression(), name)}


@pytest.mark.parametrize("target, expected", [
    (T.layers([1]).experts([0, 3]).proj("down"), {f"model.layers.1.mlp.experts.{e}.down" for e in (0, 3)}),
    (T.layers([2]).router(), {"model.layers.2.mlp.router"}),
    (T.layers([0]).shared_experts().proj("up"), {"model.layers.0.mlp.shared_experts.up"}),
    (T.lm_head(), {"lm_head"}),
    (T.attn().proj("out"), {f"model.layers.{i}.self_attn.out" for i in range(LAYERS)}),
])
def test_targets_select_their_paths(target, expected):
    assert _selected(target) == expected


def test_whole_expert_rules_match_the_merged_module_of_other_engines():
    import pcre

    assert pcre.match(T.layers([1]).experts().expression(), "model.layers.1.mlp.experts")
    assert not pcre.match(T.experts().expression(), "model.layers.1.mlp.shared_experts")


def test_layer_1_is_not_layer_11():
    import pcre

    assert not pcre.match(T.layers([1]).expression(), "model.layers.11.self_attn.q")
    assert not pcre.match(T.layers([1]).experts([1]).expression(), "model.layers.1.mlp.experts.10.up")


@pytest.mark.parametrize("left, right", itertools.product(TARGETS, repeat=2), ids=str)
def test_containment_and_overlap_agree_with_the_modules(left, right):
    a, b = _selected(left), _selected(right)
    if left.inside(right):
        assert a <= b
    if a & b:
        assert left.overlaps(right)


@pytest.mark.parametrize("build, message", [
    (lambda: T.proj("down").layers([1]), r"must come before `.proj\(\)`"),
    (lambda: T.attn().layers([1]), r"`.layers\(\)` must come before `.attn\(\)`"),
    (lambda: T.attn().experts(), "is not inside"),
    (lambda: T.router().proj("down"), "has no projections"),
    (lambda: T.layers([]), "no indexes"),
    (lambda: T.layers([-1]), "from 0"),
])
def test_targets_reject_steps_out_of_tree_order(build, message):
    with pytest.raises(ValueError, match=message):
        build()


# -- mixes -----------------------------------------------------------------


def _reference(name):
    """What the mix in the next test must do, written out by hand."""

    layer = int(name.split(".")[2]) if name.startswith("model.") else None
    if name == "lm_head":
        return 8
    if name.endswith(".router"):
        return None
    if layer == 2 and name.endswith("experts.3.down") and "shared" not in name:
        return 7
    if layer == 1:
        return 6 if ".mlp.experts." in name else 5
    if ".mlp.experts." in name:
        return 2
    return 3 if name.endswith("self_attn.out") else 4


def test_the_more_specific_setting_wins_in_every_order():
    parts = {
        "attn_out": "gptq:int3", "experts": "gptq:int2", "router": KEEP, "lm_head": "gptq:int8",
    }
    calls = [
        lambda mix: mix.layers([1], "gptq:int5"),
        lambda mix: mix.layers([1], experts="gptq:int6"),
        lambda mix: mix.override(T.layers([2]).experts([3]).proj("down"), "gptq:int7"),
    ]
    for names in (list(parts), list(reversed(parts))):
        for order in itertools.permutations(calls):
            mix = RecipeMix("gptq:int4", **{name: parts[name] for name in names})
            for call in order:
                mix = call(mix)
            assert {name: _bits(mix, name) for name in MODULES} == {name: _reference(name) for name in MODULES}


def test_a_part_inside_a_kept_part_is_quantized_and_still_yields_to_layers():
    mix = RecipeMix("gptq:int4", mlp=KEEP, experts="gptq:int2").layers([1], "gptq:int8")
    assert _bits(mix, "model.layers.0.mlp.experts.0.up") == 2
    assert _bits(mix, "model.layers.1.mlp.experts.0.up") == 8
    assert _bits(mix, "model.layers.1.mlp.shared_experts.up") is None
    assert _bits(mix, "model.layers.1.self_attn.q") == 8


def test_kept_parts_yield_to_narrower_layer_settings():
    mix = RecipeMix("gptq:int4", experts=KEEP).layers([2], experts="gptq:int8")
    assert [_bits(mix, f"model.layers.{i}.mlp.experts.0.up") for i in range(LAYERS)] == [None, None, 8]


def test_a_part_replaces_the_whole_recipe():
    base = GPTQConfig(bits=4, group_size=32, damp_percent=0.2, mse=2.0)
    lowered = RecipeMix(base, attn="gptq:int8").lower()
    module = lowered.resolve_module_config("model.layers.0.self_attn.q")
    assert (module.get("bits"), module.get("group_size"), module.get("damp_percent")) == (8, 128, 0.05)
    assert module.get("mse").norm is None
    assert base.dynamic is None and lowered.group_size == 32


def test_exl3_parts_reach_the_solver_config():
    mix = RecipeMix(
        "exl3:mcg@4",
        experts=EXL3Config(bits=2.5, codebook="q4nx", solver=LDLQSolverConfig(damping=0.1)),
        lm_head="exl3:mcg@6",
    )
    config = mix.lower()
    expert = clone_exllamav3_config_for_module(config, "model.layers.0.mlp.experts.0.up")
    other = clone_exllamav3_config_for_module(config, "model.layers.0.self_attn.q")
    head = clone_exllamav3_config_for_module(config, "lm_head")
    assert (expert.bits, expert.codebook, expert.solver.damping) == (2.5, "q4nx", 0.1)
    assert (other.bits, other.codebook, other.solver.damping) == (4, "mcg", 0.025)
    assert config.lm_head and (head.bits, head.head_bits) == (6, 6)


@pytest.mark.parametrize("build, error, message", [
    (lambda: RecipeMix("gptq:int4", routed_experts=KEEP), TypeError, "unknown part `routed_experts`.*experts, lm_head"),
    (lambda: RecipeMix(KEEP), ValueError, "base recipe must quantize"),
    (lambda: RecipeMix("gptq:int4", experts="awq:int4"), ValueError, "one method"),
    (lambda: RecipeMix("gptq:int4", experts=GPTQConfig(placement=PlacementConfig(device="cuda:7"))), ValueError, "`placement` applies to the whole"),
    (lambda: RecipeMix(GPTQConfig(dynamic={"x": {"bits": 8}})), ValueError, "write them as parts"),
    (lambda: RecipeMix("gptq:int4").layers([1], experts="gptq:int2").layers([1, 2], experts="gptq:int3")
     .layers([2, 3], experts="gptq:int5"), ValueError, "overlap and disagree"),
    (lambda: RecipeMix("gptq:int4", router=KEEP).override(T.layers([1]).router(), "gptq:int8"), ValueError,
     "set to KEEP"),
    (lambda: RecipeMix("gptq:int4").override(T(), "gptq:int8"), ValueError, "change the base"),
])
def test_a_mix_that_cannot_work_fails_when_it_is_written(build, error, message):
    with pytest.raises(error, match=message):
        build()


@pytest.mark.parametrize("mix, message", [
    (RecipeMix("gptq:int4").layers([1, 7], "gptq:int8"), "layers 7, which match no module"),
    (RecipeMix("gptq:int4").override(T.experts([2, 9]), "gptq:int8"), "experts 9, which match no module"),
    (RecipeMix("gptq:int4").override(T.mlp().proj("down_proj"), "gptq:int8"), "matches no module"),
])
def test_a_target_that_matches_nothing_fails(mix, message):
    with pytest.raises(ValueError, match=message):
        mix.check(MODULES)


# -- jobs ------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("dense")
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=EXPERTS, num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    Qwen3MoeForCausalLM(config).save(dst=path)
    write_tiny_tokenizer(path)
    return path


def _module_bits(model):
    return {
        name: module.bits for name, module in model.model.named_modules()
        if hasattr(module, "bits") and hasattr(module, "qweight")
    }


def test_the_compact_form_equals_the_long_form(checkpoint, tmp_path):
    data = CalibrationConfig(dataset=ROWS, min_length=1)
    artifact = Quantize("gptq:int4", model=checkpoint, data=data, **CPU).Run().save(tmp_path / "short")

    model = GPTQModel.load(checkpoint, quantization=GPTQConfig(bits=4, group_size=128), **CPU)
    model.quantize(data)
    model.save(tmp_path / "long")

    short, long = artifact.load(**CPU).model.state_dict(), GPTQModel.load(tmp_path / "long", **CPU).model.state_dict()
    assert short.keys() == long.keys()
    assert all(torch.equal(short[name], long[name]) for name in long)


def test_a_mix_sets_the_bits_of_saved_modules(checkpoint, tmp_path):
    small = {"group_size": 32}
    mix = (
        RecipeMix(GPTQConfig(bits=4, **small), attn_out=GPTQConfig(bits=8, **small), router=KEEP)
        .layers([1], experts=GPTQConfig(bits=2, **small))
        .override(T.layers([2]).experts().proj("down"), GPTQConfig(bits=8, **small))
    )
    job = Quantize(mix, model=checkpoint, data=CalibrationConfig(dataset=ROWS, min_length=1), **CPU)
    bits = _module_bits(job.Run().save(tmp_path / "mix").load(**CPU))
    assert bits == {
        name: _bits(mix, name) for name in MODULES
        if "router" not in name and "shared" not in name and name != "lm_head"
    }


def _run_until(job, monkeypatch, limit=None):
    """Run ``job``, optionally interrupting it, and return how many modules it started to solve."""

    started, solve = [], GPTQ.quantize

    def counted(self, *args, **kwargs):
        started.append(self)  # Modules are solved in parallel, so count them on entry.
        if limit is not None and len(started) > limit:
            raise KeyboardInterrupt
        return solve(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(GPTQ, "quantize", counted)
        with pytest.raises(KeyboardInterrupt) if limit is not None else contextlib.nullcontext():
            job.Run(checkpoint=CheckpointConfig())
    return len(started)


@pytest.mark.parametrize("parts", [None, {"experts": "gptq:int8"}], ids=["string", "mix"])
def test_running_an_interrupted_job_again_resumes(checkpoint, parts, monkeypatch):
    def job():
        recipe = RecipeMix("gptq:int4", **parts) if parts else "gptq:int4"
        return Quantize(recipe, model=checkpoint, data=CalibrationConfig(dataset=ROWS, min_length=1), **CPU)

    everything = _run_until(job(), monkeypatch)
    interrupted = job()
    # Stop inside the second layer, when only the first one is on disk.
    _run_until(interrupted, monkeypatch, limit=everything // LAYERS + 2)
    assert _run_until(interrupted, monkeypatch) == everything - everything // LAYERS


def test_an_unmatched_target_fails_before_calibration(checkpoint, monkeypatch):
    mix = RecipeMix("gptq:int4", shared_experts="gptq:int8")
    monkeypatch.setattr(GPTQModel, "quantize", None, raising=False)
    with pytest.raises(ValueError, match="`shared_experts` matches no module of this model"):
        Quantize(mix, model=checkpoint, data=ROWS, **CPU).Run()


def test_weight_only_recipes_need_no_data(checkpoint, tmp_path):
    job = Quantize(RTNConfig(bits=4, group_size=32), model=checkpoint, **CPU)
    assert set(_module_bits(job.Run().save(tmp_path / "rtn").load(**CPU)).values()) == {4}


@pytest.mark.parametrize("build, error, message", [
    (lambda: Quantize("gptq:int4", model="m").Run(), ValueError, "needs calibration data"),
    (lambda: Quantize("gptq:int4", model="m", data="one text"), TypeError, "list of texts"),
    (lambda: Quantize("gptq:int4", model="m", quantization=GPTQConfig()), TypeError, "first argument is the recipe"),
    (lambda: Quantize("gptq:int4", model=torch.nn.Linear(1, 1)), TypeError, r"call `model.quantize\(...\)`"),
    (lambda: Quantize("rtn:int4", model="m").Run(device="cpu"), TypeError, "unexpected option `device`"),
    (lambda: Quantize("rtn:int4", model="m").Run(chekpoint=1), TypeError, "did you mean `checkpoint`"),
])
def test_mistakes_fail_before_the_model_loads(build, error, message, monkeypatch):
    monkeypatch.setattr(GPTQModel, "load", None)
    with pytest.raises(error, match=message):
        build()


def test_explain_lists_the_most_specific_setting_first():
    mix = RecipeMix("exl3:mcg@4", experts="exl3:q4nx@2.5", router=KEEP).layers(range(0, 3), "exl3:mcg@8")
    assert Quantize(mix, model="m", data=ROWS).explain().splitlines() == [
        "router             keep",
        "layers 0-2         exl3 mcg 8 bit",
        "experts            exl3 q4nx 2.5 bit",
        "(everything else)  exl3 mcg 4 bit",
    ]
    assert Quantize(model="m", data=ROWS).explain() == "(everything)  gptq 4 bit group 128"
