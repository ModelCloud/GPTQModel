from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel.models import auto
from gptqmodel.models.definitions.deepseek_v4 import (
    MTP_CAPTURE_ATTENTION_MASK,
    MTP_CAPTURE_DECODE_MASK,
    MTP_CAPTURE_INPUT_IDS,
    DeepSeekV4QModel,
    patch_deepseek_v4_router_precision,
)
from gptqmodel.models.ports.native.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from gptqmodel.models.ports.native.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4ForCausalLM,
)
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.quantization.config import AutoModuleDecoderConfig
from gptqmodel.utils.exl3_router_candidates import zero_route_recovery_context


def _tiny_v4_config() -> DeepseekV4Config:
    return DeepseekV4Config(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=8,
        n_routed_experts=3,
        num_experts_per_tok=2,
        hc_mult=2,
        o_groups=2,
        o_lora_rank=8,
        sliding_window=8,
        layer_types=["sliding_attention"] * 3,
        mlp_layer_types=["moe"] * 3,
        dspark_target_layer_ids=[0, 1, 2],
        dspark_markov_rank=4,
        dspark_block_size=5,
        dspark_noise_token_id=31,
        partial_rotary_factor=0.5,
        dtype="bfloat16",
    )


@pytest.mark.parametrize(
    ("runtime", "checkpoint"),
    (
        (
            "model.layers.4.mlp.experts.7.gate_proj",
            "layers.4.ffn.experts.7.w1",
        ),
    ),
)
def test_deepseek_v4_exl3_resolves_native_checkpoint_projection(
    runtime,
    checkpoint,
):
    owner = object.__new__(DeepSeekV4QModel)
    assert owner.exllamav3_checkpoint_module_candidates(runtime) == (
        runtime,
        checkpoint,
    )


def test_deepseek_v4_model_type_selects_definition(tmp_path):
    _tiny_v4_config().save_pretrained(tmp_path)
    assert auto.check_and_get_model_definition(str(tmp_path)) is DeepSeekV4QModel


def test_deepseek_v4_module_tree_matches_v4_attention_and_fused_experts():
    layer_modules = DeepSeekV4QModel.simple_layer_modules(
        model_config=SimpleNamespace(n_routed_experts=256),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    assert "self_attn.q_a_proj" in flat_modules
    assert "self_attn.q_b_proj" in flat_modules
    assert "self_attn.kv_proj" in flat_modules
    assert "self_attn.o_b_proj" in flat_modules
    # grouped projection must stay native and should not be part of quant blocks
    assert "self_attn.o_a_proj" not in flat_modules
    assert "mlp.experts.99.gate_proj" in flat_modules
    assert "mlp.experts.99.up_proj" in flat_modules
    assert "mlp.experts.99.down_proj" in flat_modules
    assert "mlp.shared_experts.gate_proj" in flat_modules


def test_deepseek_v4_preserves_integrated_mtp_namespace() -> None:
    assert DeepSeekV4QModel.out_of_model_tensors == {
        "prefixes": ["mtp", "vision", "aligner"],
        "suffixes": [".ffn.gate.bias_vl"],
        "tensors": [
            "image_start",
            "image_end",
            "image_newline",
            "image_pad",
            "layers.0.ffn.gate.bias",
            "layers.1.ffn.gate.bias",
            "layers.2.ffn.gate.bias",
        ],
    }


def test_deepseek_v4_configures_base_replay_store_with_resolved_path(
    tmp_path,
) -> None:
    harness = object.__new__(DeepSeekV4QModel)
    root = tmp_path / "nested" / ".." / "replay"

    harness.configure_base_replay_store(root, provenance={"plan_sha256": "abc"})

    assert harness._base_replay_store_root == str((tmp_path / "replay").resolve())
    assert harness._base_replay_store_provenance == {"plan_sha256": "abc"}


def test_deepseek_v4_target_input_capture_keeps_first_layer_lazy() -> None:
    first = nn.Linear(2, 2, device="meta")
    second = nn.Linear(2, 2, device="meta")
    harness = object.__new__(DeepSeekV4QModel)
    harness.model = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([first, second]))
    )

    assert (
        harness.prepare_input_capture_layer(
            first,
            module_path="model.layers.0",
            device=torch.device("cpu"),
        )
        is first
    )
    assert first.weight.device.type == "meta"

    try:
        harness.prepare_input_capture_layer(
            second,
            module_path="model.layers.1",
            device=torch.device("cpu"),
        )
    except RuntimeError as exc:
        assert "layer zero" in str(exc)
    else:
        raise AssertionError("nonzero target input-capture layer was accepted")


def test_deepseek_v4_pre_quantize_keeps_packed_target_layer_lazy(monkeypatch) -> None:
    first = nn.Linear(2, 2, device="meta")
    harness = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(harness)
    harness.model = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([first]))
    )
    monkeypatch.setattr(
        harness,
        "shell_module_materialize",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("packed parent layer was eagerly materialized")
        ),
    )

    assert harness.pre_quantize(first) is first
    assert first.weight.device.type == "meta"


@pytest.mark.parametrize(
    ("method", "format_value"),
    [
        (SimpleNamespace(value="gptq"), None),
        (SimpleNamespace(value="awq"), None),
        (SimpleNamespace(value="rtn"), None),
    ],
)
def test_deepseek_v4_pre_quantize_materializes_non_packed_target_layer(
    monkeypatch, method, format_value
) -> None:
    """GPTQ/AWQ/RTN subsets prepare only their own projections.

    Without eager materialization the layer still holds META projections when
    the first subset rehomes it, which crashed with
    ``Tensor on device meta is not on the expected device``.
    """

    first = nn.Linear(2, 2, device="meta")
    harness = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(harness)
    harness.model = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([first]))
    )
    harness.quantize_config = SimpleNamespace(
        method=method, format=format_value, device=torch.device("cpu")
    )
    materialized = nn.Linear(2, 2)
    calls = []
    monkeypatch.setattr(
        harness,
        "shell_module_materialize",
        lambda **kwargs: calls.append(kwargs["target_submodule"]) or materialized,
    )

    assert harness.pre_quantize(first) is materialized
    assert calls == [first]


def test_deepseek_v4_pre_quantize_keeps_exl3_target_layer_lazy(monkeypatch) -> None:
    first = nn.Linear(2, 2, device="meta")
    harness = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(harness)
    harness.model = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([first]))
    )
    harness.quantize_config = SimpleNamespace(
        method=SimpleNamespace(value="exl3"), format=None
    )
    monkeypatch.setattr(
        harness,
        "shell_module_materialize",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("packed parent layer was eagerly materialized")
        ),
    )

    assert harness.pre_quantize(first) is first


def test_auto_decoder_materializes_unquantized_linear_subclass_with_its_forward(
    monkeypatch,
) -> None:
    class GroupedLinear(nn.Linear):
        pass

    target = GroupedLinear(2, 4, bias=False, device="meta")
    named = SimpleNamespace(
        full_name="model.layers.0.self_attn.o_a_proj",
        state={},
    )
    harness = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(harness)
    harness.model = nn.Module()
    harness.model.proj = target
    harness.quantize_config = SimpleNamespace(
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)]
    )
    harness.auto_module_decoder_events = []
    harness.checkpoint_source = SimpleNamespace(
        checkpoint_tensors_for_submodule=lambda **_kwargs: {
            "weight": torch.zeros((4, 2), dtype=torch.float8_e4m3fn),
            "weight_scale": torch.ones((), dtype=torch.float32),
        }
    )
    decoded = GroupedLinear(2, 4, bias=False, dtype=torch.bfloat16)
    monkeypatch.setattr(harness, "_decoder_weight_format", lambda **_kwargs: "fp8")
    monkeypatch.setattr(
        harness,
        "_build_decoder_quant_source_module",
        lambda *_args, **_kwargs: decoded,
    )
    monkeypatch.setattr(
        harness,
        "_build_decoder_forward_module",
        lambda *, quant_source, device: quant_source.to(device),
    )
    monkeypatch.setattr(
        harness,
        "_replace_live_submodule",
        lambda _current, replacement, module_path=None: replacement,
    )

    replacement = harness._prepare_auto_decoder_forward_module(
        target_submodule=target,
        device=torch.device("cpu"),
        named_module=named,
    )

    assert isinstance(replacement, GroupedLinear)
    assert named.state["auto_module_decoder"]["target_dtype"] == torch.bfloat16
    assert named.state["auto_module_decoder_forward_mode"] == "decode"


class _RecoveryExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 3, bias=False)
        self.up_proj = nn.Linear(4, 3, bias=False)
        self.down_proj = nn.Linear(3, 4, bias=False)


class _RecoveryRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_dim = 4
        self.top_k = 6
        self.weight = nn.Parameter(torch.zeros(13, 4))
        self.register_buffer(
            "e_score_correction_bias",
            torch.arange(13, 0, -1, dtype=torch.float32),
        )
        self.score_fn = torch.sigmoid

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat.float(), self.weight.float())
        scores = self.score_fn(logits)
        indices = torch.topk(
            scores + self.e_score_correction_bias,
            self.top_k,
            dim=-1,
            sorted=False,
        ).indices
        weights = scores.gather(1, indices)
        return logits, weights, indices


class _RecoveryMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = _RecoveryRouter()
        self.experts = nn.ModuleList([_RecoveryExpert() for _ in range(13)])
        self.act_fn = F.silu
        self.limit = 2.5


def _recovery_processor(task_names: tuple[str, ...], natural_count: int):
    return SimpleNamespace(
        tasks={
            task_name: {"route_evidence": {"expert_route_count": natural_count}}
            for task_name in task_names
        }
    )


def _recovery_capture(columns: int, natural_count: int):
    device = torch.device("cpu")
    return SimpleNamespace(
        columns=columns,
        nsamples=natural_count,
        H=None,
        _device_hessian_partials={
            device: torch.eye(columns, dtype=torch.float32).mul(natural_count)
        },
        _device_sample_counts={device: natural_count},
        _hessian_dirty=True,
        _final_hessian_device_hint=device,
    )


def _capture_linear_input(capture):
    def hook(_module, inputs, _output):
        values = inputs[0].reshape(-1, capture.columns).float()
        device = next(iter(capture._device_hessian_partials))
        capture._device_hessian_partials[device].add_(values.T @ values)
        count = int(values.shape[0])
        capture._device_sample_counts[device] += count
        capture.nsamples += count

    return hook


def test_deepseek_v4_recovery_uses_rank_seven_for_declared_expert_only() -> None:
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    block._gptqmodel_mtp_block_index = 0
    shell = nn.Module()
    shell.mtp = nn.ModuleList([block])
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        "mlp.experts.6.gate_proj": SimpleNamespace(
            full_name="mtp.0.mlp.experts.6.gate_proj"
        ),
        "mlp.experts.6.up_proj": SimpleNamespace(
            full_name="mtp.0.mlp.experts.6.up_proj"
        ),
    }
    task_names = tuple(sorted(subset))
    processor = _recovery_processor(task_names, natural_count=0)
    calls = []
    handles = []
    for expert_index, expert in enumerate(block.mlp.experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            handles.append(
                getattr(expert, projection).register_forward_hook(
                    lambda _module,
                    _args,
                    _output,
                    key=(expert_index, projection): calls.append(key)
                )
            )
    pause_events = []
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, value: pause_events.append(value)
    )
    try:
        with zero_route_recovery_context(
            adapter,
            looper=looper,
            processor=processor,
            layer_module=block,
            subset=subset,
            task_names=task_names,
        ):
            ffn_input = torch.randn(1, 1024, 4)
            block._gptqmodel_mtp_zero_route_force(
                0,
                block,
                ffn_input,
                torch.zeros(1, 1024, dtype=torch.long),
            )
            block.mlp.gate(ffn_input)
            with block._gptqmodel_mtp_normal_mlp_capture_context():
                pass
    finally:
        for handle in handles:
            handle.remove()

    assert calls == [(6, "gate_proj"), (6, "up_proj")]
    assert pause_events == [True, False]
    assert {
        task["zero_route_recovery_capture"]["candidate_rows_selected"]
        for task in processor.tasks.values()
    } == {1024}
    assert {
        task["zero_route_recovery_capture"]["candidate_rank_histogram"]["7"]
        for task in processor.tasks.values()
    } == {1024}
    assert not hasattr(block, "_gptqmodel_mtp_zero_route_force")
    assert not hasattr(block, "_gptqmodel_mtp_normal_mlp_capture_context")


def test_deepseek_v4_target_learned_router_uses_same_recovery_policy() -> None:
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    inner = nn.Module()
    inner.layers = nn.ModuleList([block])
    shell = nn.Module()
    shell.model = inner
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        "mlp.experts.6.gate_proj": SimpleNamespace(
            full_name="model.layers.0.mlp.experts.6.gate_proj"
        ),
        "mlp.experts.6.up_proj": SimpleNamespace(
            full_name="model.layers.0.mlp.experts.6.up_proj"
        ),
    }
    task_names = tuple(sorted(subset))
    processor = _recovery_processor(task_names, natural_count=1014)
    processor._mask_tls = SimpleNamespace(value=torch.tensor([True] * 10 + [False] * 2))
    calls = []
    handles = []
    expert = block.mlp.experts[6]
    for projection in ("gate_proj", "up_proj"):
        handles.append(
            getattr(expert, projection).register_forward_hook(
                lambda _module, _args, _output, key=projection: calls.append(key)
            )
        )
    pause_events = []
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, value: pause_events.append(value)
    )
    try:
        with zero_route_recovery_context(
            adapter,
            looper=looper,
            processor=processor,
            layer_module=block,
            subset=subset,
            task_names=task_names,
        ):
            block.mlp.gate(torch.randn(1, 12, 4))
    finally:
        for handle in handles:
            handle.remove()

    assert calls == ["gate_proj", "up_proj"]
    assert pause_events == [True, False]
    assert {
        task["zero_route_recovery_capture"]["candidate_rows_observed"]
        for task in processor.tasks.values()
    } == {10}
    assert {
        task["zero_route_recovery_capture"]["candidate_rows_selected"]
        for task in processor.tasks.values()
    } == {10}


def test_deepseek_v4_recovery_replays_rank_rows_from_capture_spool() -> None:
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    inner = nn.Module()
    inner.layers = nn.ModuleList([block])
    shell = nn.Module()
    shell.model = inner
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        f"mlp.experts.6.{projection}": SimpleNamespace(
            full_name=f"model.layers.0.mlp.experts.6.{projection}"
        )
        for projection in ("gate_proj", "up_proj")
    }
    task_names = tuple(sorted(subset))
    processor = _recovery_processor(task_names, natural_count=1014)
    router_input = torch.randn(10, 4)
    candidate_indices = torch.full((10, 6), 12, dtype=torch.int64)
    candidate_indices[:, 0] = 6
    candidate_gaps = torch.arange(60, dtype=torch.float32).reshape(10, 6)

    class _Spool:
        phase = "gate-up"
        key = {"expected_batches": 1}
        committed_indices = frozenset({0})

        @staticmethod
        def load(batch_index):
            assert batch_index == 0
            return {
                "router_input": router_input,
                "candidate_indices": candidate_indices,
                "candidate_score_gaps": candidate_gaps,
            }, {}

    processor._active_capture_batch_spool = _Spool()
    calls = []
    handles = []
    expert = block.mlp.experts[6]
    handles.append(
        expert.gate_proj.register_forward_hook(
            lambda _module, _args, _output: calls.append("gate_proj")
        )
    )
    expert.up_proj = HookedLinear.from_linear(expert.up_proj)
    expert.up_proj.forward_hook = lambda _module, _args, _output: calls.append(
        "up_proj"
    )
    expert.up_proj.forward_hook_last = True
    try:
        with zero_route_recovery_context(
            adapter,
            looper=SimpleNamespace(_set_processor_hooks_paused=lambda *_args: None),
            processor=processor,
            layer_module=block,
            subset=subset,
            task_names=task_names,
        ) as replay_required:
            assert replay_required is False
    finally:
        for handle in handles:
            handle.remove()

    assert calls == ["gate_proj", "up_proj"]
    assert expert.up_proj.forward_hook_last is True
    assert {
        task["zero_route_recovery_capture"]["candidate_rows_selected"]
        for task in processor.tasks.values()
    } == {10}
    assert {
        task["zero_route_recovery_capture"]["candidate_rank_histogram"]["7"]
        for task in processor.tasks.values()
    } == {10}


def test_deepseek_v4_recovery_uses_identity_only_for_rank_shortfall() -> None:
    torch.manual_seed(0xD54)
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    block._gptqmodel_mtp_block_index = 0
    shell = nn.Module()
    shell.mtp = nn.ModuleList([block])
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        f"mlp.experts.6.{projection}": SimpleNamespace(
            full_name=f"mtp.0.mlp.experts.6.{projection}"
        )
        for projection in ("gate_proj", "up_proj")
    }
    task_names = tuple(sorted(subset))
    natural_count = 300
    processor = _recovery_processor(task_names, natural_count=natural_count)
    captures = {}
    handles = []
    expert = block.mlp.experts[6]
    for task_name in task_names:
        projection = task_name.rsplit(".", 1)[-1]
        capture = _recovery_capture(4, natural_count)
        capture.columns = np.int64(capture.columns)
        captures[projection] = capture
        processor.tasks[task_name]["capture"] = capture
        handles.append(
            getattr(expert, projection).register_forward_hook(
                _capture_linear_input(capture)
            )
        )
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, _value: None
    )
    candidates = torch.randn(1, 381, 4)
    try:
        with zero_route_recovery_context(
            adapter,
            looper=looper,
            processor=processor,
            layer_module=block,
            subset=subset,
            task_names=task_names,
        ):
            block._gptqmodel_mtp_zero_route_force(
                0,
                block,
                candidates,
                torch.zeros(1, 381, dtype=torch.long),
            )
            block.mlp.gate(candidates)
    finally:
        for handle in handles:
            handle.remove()

    identity_count = 1024 - natural_count - 381
    expected = (
        torch.eye(4, dtype=torch.float32).mul(natural_count + identity_count)
        + candidates.reshape(-1, 4).float().T @ candidates.reshape(-1, 4).float()
    )
    for capture in captures.values():
        assert capture.nsamples == 1024
        assert sum(capture._device_sample_counts.values()) == 1024
        torch.testing.assert_close(
            next(iter(capture._device_hessian_partials.values())),
            expected,
        )
    summaries = {
        task["zero_route_recovery_capture"]["recovery_mode"]
        for task in processor.tasks.values()
    }
    assert summaries == {"empirical-plus-identity-hessian"}
    assert {
        task["zero_route_recovery_capture"]["router_augmented_sample_count"]
        for task in processor.tasks.values()
    } == {381}
    assert {
        task["zero_route_recovery_capture"]["identity_calibration_count"]
        for task in processor.tasks.values()
    } == {identity_count}


def test_deepseek_v4_positive_route_without_near_rows_uses_identity_residual() -> None:
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    block._gptqmodel_mtp_block_index = 0
    shell = nn.Module()
    shell.mtp = nn.ModuleList([block])
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    task_name = "mlp.experts.12.gate_proj"
    subset = {task_name: SimpleNamespace(full_name="mtp.0.mlp.experts.12.gate_proj")}
    natural_count = 13
    capture = _recovery_capture(4, natural_count)
    processor = _recovery_processor((task_name,), natural_count=natural_count)
    processor.tasks[task_name]["capture"] = capture
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, _value: None
    )
    ffn_input = torch.randn(1, 32, 4)
    with zero_route_recovery_context(
        adapter,
        looper=looper,
        processor=processor,
        layer_module=block,
        subset=subset,
        task_names=(task_name,),
    ):
        block._gptqmodel_mtp_zero_route_force(
            0,
            block,
            ffn_input,
            torch.zeros(1, 32, dtype=torch.long),
        )
        block.mlp.gate(ffn_input)

    assert capture.nsamples == 1024
    torch.testing.assert_close(
        next(iter(capture._device_hessian_partials.values())),
        torch.eye(4, dtype=torch.float32).mul(1024),
    )
    summary = processor.tasks[task_name]["zero_route_recovery_capture"]
    assert summary["recovery_mode"] == "empirical-plus-identity-hessian"
    assert summary["router_augmented_sample_count"] == 0
    assert summary["identity_calibration_count"] == 1011
    assert summary["candidate_score_gap"] is None


def test_deepseek_v4_zero_route_down_recovery_uses_native_swiglu_input() -> None:
    torch.manual_seed(0xD0A4)
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    block.mlp.act_fn = torch.tanh
    block.mlp.limit = 0.25
    block._gptqmodel_mtp_block_index = 0
    shell = nn.Module()
    shell.mtp = nn.ModuleList([block])
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        "mlp.experts.6.down_proj": SimpleNamespace(
            full_name="mtp.0.mlp.experts.6.down_proj"
        )
    }
    expert_input = torch.randn(2, 5, 4)
    expert = block.mlp.experts[6]
    expected = torch.tanh(
        expert.gate_proj(expert_input.reshape(-1, 4)).clamp(max=0.25)
    ) * expert.up_proj(expert_input.reshape(-1, 4)).clamp(min=-0.25, max=0.25)
    observed = []
    handle = expert.down_proj.register_forward_pre_hook(
        lambda _module, args: observed.append(args[0].detach().clone())
    )
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, _value: None
    )
    task_names = ("mlp.experts.6.down_proj",)
    processor = _recovery_processor(task_names, natural_count=1014)
    try:
        with zero_route_recovery_context(
            adapter,
            looper=looper,
            processor=processor,
            layer_module=block,
            subset=subset,
            task_names=task_names,
        ):
            block._gptqmodel_mtp_zero_route_force(
                0,
                block,
                expert_input,
                torch.zeros(2, 5, dtype=torch.long),
            )
            block.mlp.gate(expert_input)
    finally:
        handle.remove()

    assert len(observed) == 1
    torch.testing.assert_close(observed[0], expected)


def test_deepseek_v4_true_zero_without_near_rows_uses_identity_hessian() -> None:
    block = nn.Module()
    block.mlp = _RecoveryMLP()
    block._gptqmodel_mtp_block_index = 0
    shell = nn.Module()
    shell.mtp = nn.ModuleList([block])
    adapter = object.__new__(DeepSeekV4QModel)
    nn.Module.__init__(adapter)
    adapter.model = shell
    subset = {
        f"mlp.experts.12.{projection}": SimpleNamespace(
            full_name=f"mtp.0.mlp.experts.12.{projection}"
        )
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    task_names = tuple(sorted(subset))
    columns = {"gate_proj": 4, "up_proj": 4, "down_proj": 3}
    processor = SimpleNamespace(tasks={})
    for task_name in task_names:
        projection = task_name.rsplit(".", 1)[-1]
        processor.tasks[task_name] = {
            "route_evidence": {"expert_route_count": 0},
            "capture": SimpleNamespace(
                columns=columns[projection],
                nsamples=0,
                H=None,
                _device_hessian_partials={},
                _device_sample_counts={},
                _hessian_dirty=False,
                _final_hessian_device_hint=torch.device("cpu"),
            ),
        }
    looper = SimpleNamespace(
        _set_processor_hooks_paused=lambda _processor, _value: None
    )
    ffn_input = torch.randn(1, 1024, 4)
    with zero_route_recovery_context(
        adapter,
        looper=looper,
        processor=processor,
        layer_module=block,
        subset=subset,
        task_names=task_names,
    ):
        block._gptqmodel_mtp_zero_route_force(
            0,
            block,
            ffn_input,
            torch.zeros(1, 1024, dtype=torch.long),
        )
        block.mlp.gate(ffn_input)

    for task_name, task in processor.tasks.items():
        capture = task["capture"]
        assert capture.nsamples == 1024
        torch.testing.assert_close(
            capture.H,
            torch.eye(capture.columns, dtype=torch.float32) * 2.0,
        )
        assert task["zero_route_recovery_capture"] == {
            "recovery_mode": "identity-hessian",
            "router_augmented_sample_count": 0,
            "identity_calibration_count": 1024,
            "candidate_rows_observed": 0,
            "candidate_rows_selected": 0,
            "candidate_rank_histogram": {
                "7": 0,
                "8": 0,
                "9": 0,
                "10": 0,
                "11": 0,
                "12": 0,
            },
            "candidate_score_gap": None,
        }


def test_deepseek_v4_preserves_original_token_mask_metadata_without_forwarding_it() -> (
    None
):
    config = _tiny_v4_config()
    harness = object.__new__(DeepSeekV4QModel)
    harness.model = SimpleNamespace(config=config)
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.tensor([[0, 1, 1]])
    labels = torch.tensor([[-100, -100, 3]])
    harness.begin_input_capture_example(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        },
        batch_device=torch.device("cpu"),
    )
    captured = harness.capture_first_layer_input_kwargs(
        args=(),
        kwargs={},
        batch_device=torch.device("cpu"),
        layer_input_kwargs={"ordinary": torch.tensor(1)},
    )
    harness.end_input_capture_example()

    assert torch.equal(captured[MTP_CAPTURE_INPUT_IDS], input_ids)
    assert torch.equal(captured[MTP_CAPTURE_ATTENTION_MASK], attention_mask)
    assert captured[MTP_CAPTURE_DECODE_MASK].tolist() == [[False, True, False]]
    replay_kwargs = harness.prepare_layer_replay_kwargs(
        layer=nn.Identity(),
        layer_input=[torch.zeros(1, 3, config.hidden_size)],
        additional_inputs=dict(captured),
        target_device=torch.device("cpu"),
    )
    assert MTP_CAPTURE_INPUT_IDS not in replay_kwargs
    assert MTP_CAPTURE_ATTENTION_MASK not in replay_kwargs
    assert MTP_CAPTURE_DECODE_MASK not in replay_kwargs
    assert "ordinary" in replay_kwargs


def test_deepseek_v4_raw_text_calibration_marks_causal_replay_positions() -> None:
    config = _tiny_v4_config()
    harness = object.__new__(DeepSeekV4QModel)
    harness.model = SimpleNamespace(config=config)
    input_ids = torch.tensor([[1, 2, 3, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0]])

    harness.begin_input_capture_example(
        {"input_ids": input_ids, "attention_mask": attention_mask},
        batch_device=torch.device("cpu"),
    )
    captured = harness.capture_first_layer_input_kwargs(
        args=(),
        kwargs={},
        batch_device=torch.device("cpu"),
        layer_input_kwargs={},
    )
    harness.end_input_capture_example()

    assert captured[MTP_CAPTURE_DECODE_MASK].tolist() == [[True, True, False, False]]


class _LearnedRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_dim = 4
        self.top_k = 2
        self.routed_scaling_factor = 1.5
        self.score_fn = nn.Softplus()
        self.weight = nn.Parameter(
            torch.tensor(
                [[1, 2, 3, 4], [4, 3, 2, 1], [1, -1, 1, -1]],
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )
        self.register_buffer("e_score_correction_bias", torch.tensor([0.1, -0.2, 0.3]))


class _HashRouter(_LearnedRouter):
    def __init__(self) -> None:
        super().__init__()
        del self.e_score_correction_bias
        self.register_buffer("tid2eid", torch.tensor([[0, 2], [1, 0]]))


class _Mlp(nn.Module):
    def __init__(self, gate: nn.Module) -> None:
        super().__init__()
        self.gate = gate


class _Layer(nn.Module):
    def __init__(self, gate: nn.Module) -> None:
        super().__init__()
        self.mlp = _Mlp(gate)


class _RouterModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_Layer(_HashRouter()), _Layer(_LearnedRouter())]
        )


def test_deepseek_v4_router_patch_uses_fp32_without_promoting_stored_weights() -> None:
    model = _RouterModel()
    assert patch_deepseek_v4_router_precision(model) == 2
    assert patch_deepseek_v4_router_precision(model) == 2
    hidden = torch.tensor([[1.0, 0.5, -0.25, 2.0]], dtype=torch.bfloat16)

    learned = model.model.layers[1].mlp.gate
    logits, weights, indices = learned(hidden)
    expected_logits = F.linear(hidden.float(), learned.weight.float())
    expected_scores = learned.score_fn(expected_logits)
    expected_indices = torch.topk(
        expected_scores + learned.e_score_correction_bias,
        2,
        dim=-1,
        sorted=False,
    ).indices
    expected_weights = expected_scores.gather(1, expected_indices)
    expected_weights /= expected_weights.sum(dim=-1, keepdim=True) + 1e-20
    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(weights, expected_weights * 1.5)
    assert torch.equal(indices, expected_indices)
    assert learned.weight.dtype is torch.bfloat16
    assert logits.dtype is torch.float32
    assert weights.dtype is torch.float32

    hashed = model.model.layers[0].mlp.gate
    _, hash_weights, hash_indices = hashed(hidden, torch.tensor([[1]]))
    assert hash_indices.tolist() == [[1, 0]]
    assert hash_weights.dtype is torch.float32


def test_deepseek_v4_after_load_preserves_source_fp32_and_requires_router_coverage() -> (
    None
):
    model = DeepseekV4ForCausalLM(_tiny_v4_config()).to(dtype=torch.bfloat16)
    harness = object.__new__(DeepSeekV4QModel)
    assert DeepSeekV4QModel.after_model_load(harness, model) is model

    assert model.model.hc_head.hc_fn.dtype is torch.float32
    assert model.model.hc_head.hc_base.dtype is torch.float32
    assert model.model.hc_head.hc_scale.dtype is torch.float32
    assert model.model.norm.weight.dtype is torch.bfloat16
    assert model.lm_head.weight.dtype is torch.bfloat16
    for layer in model.model.layers:
        assert layer.attn_hc.fn.dtype is torch.float32
        assert layer.attn_hc.base.dtype is torch.float32
        assert layer.attn_hc.scale.dtype is torch.float32
        assert layer.ffn_hc.fn.dtype is torch.float32
        assert layer.ffn_hc.base.dtype is torch.float32
        assert layer.ffn_hc.scale.dtype is torch.float32
        assert layer.self_attn.sinks.dtype is torch.float32

    model.model.layers[-1].mlp.gate = nn.Identity()
    try:
        DeepSeekV4QModel.after_model_load(harness, model)
    except RuntimeError as exc:
        assert "router" in str(exc)
        assert "coverage mismatch" in str(exc)
    else:
        raise AssertionError("missing DeepSeek V4 router coverage was accepted")


def _tiny_v4_quantizable_config() -> DeepseekV4Config:
    """Tiny V4 whose smallest linear is wide enough for a CPU 4-bit pack.

    ``_tiny_v4_config`` above keeps hidden size 16 for fast attention tests,
    which no 4-bit kernel can pack (``in_features`` 8 is not divisible by a
    supported group size). This variant keeps the same layer shape with hidden
    size 64 so RTN can quantize it with ``group_size=-1`` on CPU.
    """

    return DeepseekV4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=8,
        n_routed_experts=3,
        num_experts_per_tok=2,
        hc_mult=2,
        o_groups=2,
        o_lora_rank=8,
        sliding_window=8,
        layer_types=["sliding_attention"] * 3,
        mlp_layer_types=["moe"] * 3,
        dspark_target_layer_ids=[0, 1, 2],
        dspark_markov_rank=4,
        dspark_block_size=5,
        dspark_noise_token_id=31,
        partial_rotary_factor=0.5,
        dtype="bfloat16",
    )


def _v4_runtime_names(model) -> set[str]:
    names = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    names.update(name for name, _ in model.named_buffers(remove_duplicate=False))
    return names


def _saved_tensors(checkpoint_dir) -> dict:
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(checkpoint_dir.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors


def test_rtn_round_trip_keeps_the_deepseek_v4_final_norm(tmp_path):
    """#5131: a GPT-QModel V4 checkpoint must reload its own runtime keys.

    The writer stores runtime keys, so ``model.norm.weight`` is in the
    checkpoint. The loader's HF conversion-map fallback used to apply
    ``\\.norm\\.`` -> ``.kv_norm.`` to it, report ``model.norm.weight`` as
    unmaterialized and raise. Before #4810 the same rename loaded the final
    norm at its init value of 1.0, so this test also pins the tensor values.
    """

    from gptqmodel import GPTQModel
    from gptqmodel.models.loader import _checkpoint_key_converter
    from gptqmodel.quantization.config import FORMAT, CalibrationConfig, RTNConfig
    from gptqmodel.utils.backend import BACKEND
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    dense_dir = tmp_path / "dense"
    quantized_dir = tmp_path / "quantized"

    torch.manual_seed(0)
    model = DeepseekV4ForCausalLM(_tiny_v4_quantizable_config())
    # The final norm initializes to ones; a distinct ramp proves the saved
    # tensor is loaded instead of the init value.
    with torch.no_grad():
        model.model.norm.weight.copy_(
            torch.linspace(0.1, 2.0, model.model.norm.weight.numel())
        )
    model.save_pretrained(dense_dir)
    build_wordlevel_tokenizer().save_pretrained(dense_dir)
    source_norm = _saved_tensors(dense_dir)["model.norm.weight"].float()

    generator = torch.Generator().manual_seed(0)
    calibration = [
        {
            "input_ids": torch.randint(5, 120, (1, length), generator=generator),
            "attention_mask": torch.ones(1, length, dtype=torch.long),
        }
        for length in (12, 20, 8)
    ]

    wrapped = GPTQModel.load(
        str(dense_dir),
        RTNConfig(bits=4, group_size=-1, format=FORMAT.GPTQ, device="cpu"),
        dtype=torch.bfloat16,
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.GPTQ_TORCH,
    )

    input_ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
    with torch.inference_mode():
        expected_logits = wrapped.model(input_ids).logits.float().clone()
    expected_norm = wrapped.model.model.norm.weight.detach().float().clone()
    # A final norm of exactly 1.0 is the pre-#4810 silent-load symptom.
    assert abs(expected_norm.abs().mean().item() - 1.0) > 1e-2

    wrapped.save(quantized_dir)

    saved = _saved_tensors(quantized_dir)
    assert "model.norm.weight" in saved
    assert "model.kv_norm.weight" not in saved
    assert torch.equal(saved["model.norm.weight"].float(), expected_norm)

    reloaded = GPTQModel.load(
        str(quantized_dir), dtype=torch.bfloat16, device="cpu", backend=BACKEND.GPTQ_TORCH
    )
    loaded_norm = reloaded.model.model.norm.weight.detach().float()
    assert torch.equal(loaded_norm, expected_norm)
    # The values come from the source checkpoint, not the 1.0 initializer.
    torch.testing.assert_close(loaded_norm, source_norm, atol=1e-2, rtol=1e-2)

    converter = _checkpoint_key_converter(DeepSeekV4QModel, wrapped.model, to_runtime=True)
    assert converter("model.norm.weight") == "model.norm.weight"

    with torch.inference_mode():
        logits = reloaded.model(input_ids).logits.float()
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, expected_logits, atol=1e-2, rtol=1e-2)


def test_deepseek_v4_source_layout_keys_convert_to_runtime_names(tmp_path):
    """The conversion map must still rename the HF source layout.

    ``layers.N.attn.norm.weight`` needs two declared renames before it reaches
    the runtime ``self_attn.kv_norm.weight``. The idempotence guard must not
    suppress them while it keeps runtime keys untouched.
    """

    from gptqmodel.models.loader import _checkpoint_key_converter

    torch.manual_seed(0)
    model = DeepseekV4ForCausalLM(_tiny_v4_quantizable_config())
    model.save_pretrained(tmp_path)
    source_keys = set(_saved_tensors(tmp_path))

    converter = _checkpoint_key_converter(DeepSeekV4QModel, model, to_runtime=True)
    runtime_names = _v4_runtime_names(model)

    # Source-position renames still apply, including the multi-rule chain.
    assert converter("model.layers.0.attn.norm.weight") == (
        "model.layers.0.self_attn.kv_norm.weight"
    )
    assert converter("model.layers.0.attn_norm.weight") == "model.layers.0.input_layernorm.weight"
    assert converter("model.layers.0.ffn.gate.bias") == (
        "model.layers.0.mlp.gate.e_score_correction_bias"
    )
    assert converter("head.weight") == "lm_head.weight"

    # Every non-expert source key lands on a runtime name. Expert weights are
    # fused by a WeightConverter, so they are not 1:1 renames.
    unmapped = sorted(
        key for key in source_keys if ".experts." not in key and converter(key) not in runtime_names
    )
    assert unmapped == []

    # Converting the runtime layout is the identity.
    assert [name for name in runtime_names if converter(name) != name] == []


def test_default_quantize_keeps_integrated_mtp_tensors_native(tmp_path):
    """A default quantize never builds or quantizes the integrated MTP blocks.

    The target model has no ``mtp`` module, so the writer republishes every
    source ``mtp.*`` tensor byte-for-byte through ``out_of_model_tensors``.
    """

    from safetensors.torch import load_file, save_file

    from gptqmodel import GPTQModel
    from gptqmodel.quantization.config import FORMAT, CalibrationConfig, RTNConfig
    from gptqmodel.utils.backend import BACKEND
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    dense_dir = tmp_path / "dense"
    torch.manual_seed(0)
    DeepseekV4ForCausalLM(_tiny_v4_quantizable_config()).save_pretrained(dense_dir)
    build_wordlevel_tokenizer().save_pretrained(dense_dir)
    (shard,) = dense_dir.glob("*.safetensors")
    generator = torch.Generator().manual_seed(1)
    mtp = {
        "mtp.0.attn_norm.weight": torch.randn(64, generator=generator).to(torch.bfloat16),
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(64, 64, generator=generator).to(torch.bfloat16),
        "mtp.0.ffn.experts.0.w1.scale": torch.rand(64, 1, generator=generator),
        "mtp.2.hc_head_fn": torch.randn(2, 128, generator=generator),
    }
    save_file({**load_file(str(shard)), **mtp}, str(shard), metadata={"format": "pt"})

    wrapped = GPTQModel.load(
        str(dense_dir),
        RTNConfig(bits=4, group_size=-1, format=FORMAT.GPTQ, device="cpu"),
        dtype=torch.bfloat16,
        backend=BACKEND.GPTQ_TORCH,
    )
    assert not hasattr(wrapped.model, "mtp")
    calibration = [{"input_ids": torch.randint(5, 120, (1, 12), generator=generator)}]
    wrapped.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.save(tmp_path / "quantized")

    saved = _saved_tensors(tmp_path / "quantized")
    assert sorted(name for name in saved if name.startswith("mtp.")) == sorted(mtp)
    for name, tensor in mtp.items():
        assert saved[name].dtype == tensor.dtype and torch.equal(saved[name], tensor), name
