import inspect
import types

import pytest
import torch
from torch import nn

from gptqmodel.looper import awq_processor
from gptqmodel.looper.awq_processor import AWQProcessor, _AWQScaleGroupError
from gptqmodel.quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig


class _TrackingRotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))
        self.calls = []

    def forward(self, x, position_ids):
        self.calls.append((self.inv_freq.device, x.device, position_ids.device))
        if self.inv_freq.device != x.device:
            raise RuntimeError(
                f"rotary/device mismatch: inv_freq={self.inv_freq.device}, x={x.device}"
            )
        return x, x


class _MetaSelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False, device="meta")

    def forward(self, x, position_embeddings=None, position_ids=None):
        assert position_embeddings is not None
        assert position_ids is not None
        cos, sin = position_embeddings
        assert cos.device == x.device
        assert sin.device == x.device
        assert position_ids.device == x.device
        return x


class _RecordingMetaSelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False, device="meta")
        self.position_embeddings = "unset"

    def forward(self, x, position_embeddings=None, position_ids=None):
        self.position_embeddings = position_embeddings
        assert position_ids is not None
        return x


class _RecordingSelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.position_embeddings = "unset"

    def forward(self, x, position_embeddings=None, position_ids=None):
        self.position_embeddings = position_embeddings
        assert position_ids is not None
        return x


class _SeqLenTrackingRotary(nn.Module):
    """DeepSeek-V2/VL2 rotary: the native forward requires ``seq_len``."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))
        self.calls = []

    def forward(self, x, position_ids, seq_len):
        self.calls.append(seq_len)
        shape = (*position_ids.shape, 4)
        return torch.ones(shape), torch.zeros(shape)


class _UnderivableRotary(nn.Module):
    """A rotary requiring replay context the processor cannot reconstruct."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))

    def forward(self, x, position_ids, cache_position):
        return torch.ones_like(x), torch.zeros_like(x)


class _TypedTrackingRotary(nn.Module):
    """Rotary embedding that requires the per-layer-type selector."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))
        self.calls = []


class _LayerTypeTrackingRotary(_TypedTrackingRotary):
    def forward(self, x, position_ids, layer_type):
        self.calls.append(layer_type)
        return x, x


class _AttentionTypeTrackingRotary(_TypedTrackingRotary):
    def forward(self, x, position_ids, attention_type):
        self.calls.append(attention_type)
        return x, x


class _TypedSelfAttention(nn.Module):
    def __init__(self, parameter_name: str = "layer_type", value: str = "sliding_attention") -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False, device="meta")
        setattr(self, parameter_name, value)

    def forward(self, x, position_embeddings=None, position_ids=None):
        assert position_embeddings is not None
        assert position_ids is not None
        return x


class _TypedDecoderLayer(nn.Module):
    """Decoder layer passed as `module2inspect` for a later AWQ group."""

    def __init__(self, parameter_name: str = "layer_type", value: str = "full_attention") -> None:
        super().__init__()
        self.self_attn = _TypedSelfAttention(parameter_name, value)

    def forward(self, x, position_embeddings=None, position_ids=None):
        assert position_embeddings is not None
        assert position_ids is not None
        return x


def _make_processor(rotary: nn.Module, *, preserve_explicit_position_embeddings: bool = False) -> AWQProcessor:
    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ,
        format=FORMAT.GEMM,
        group_size=128,
    )
    model = types.SimpleNamespace(model=types.SimpleNamespace(rotary_emb=rotary))
    return AWQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(
            rotary_embedding=None,
            awq_preserve_explicit_position_embeddings=preserve_explicit_position_embeddings,
        ),
        model=model,
        calculate_w_wq_diff=False,
    )


def test_module_forward_builds_rotary_embeddings_on_module_device():
    rotary = _TrackingRotary()
    processor = _make_processor(rotary)
    attn = _MetaSelfAttention()
    hidden_states = torch.empty(2, 3, 4, device="meta")

    output = processor._module_forward(hidden_states, attn, {})

    assert output.device == torch.device("meta")
    assert rotary.inv_freq.device == torch.device("cpu")
    assert rotary.calls == []
    assert "meta" in processor._rotary_cache

    cached_rotary = processor._rotary_cache["meta"]
    assert cached_rotary is not rotary
    assert cached_rotary.calls == [
        (torch.device("meta"), torch.device("meta"), torch.device("meta"))
    ]


def test_module_forward_rebuilds_explicit_position_embeddings_by_default():
    rotary = _TrackingRotary()
    processor = _make_processor(rotary)
    attn = _RecordingMetaSelfAttention()
    hidden_states = torch.empty(2, 3, 4, device="meta")

    output = processor._module_forward(
        hidden_states,
        attn,
        {"position_embeddings": None},
    )

    assert output.device == torch.device("meta")
    assert isinstance(attn.position_embeddings, tuple)
    assert processor._rotary_cache["meta"].calls


def test_module_forward_preserves_explicit_none_position_embeddings_when_model_opts_in():
    rotary = _TrackingRotary()
    processor = _make_processor(rotary, preserve_explicit_position_embeddings=True)
    attn = _RecordingMetaSelfAttention()
    hidden_states = torch.empty(2, 3, 4, device="meta")

    output = processor._module_forward(
        hidden_states,
        attn,
        {"position_embeddings": None},
    )

    assert output.device == torch.device("meta")
    assert attn.position_embeddings is None
    assert rotary.calls == []
    assert processor._rotary_cache == {}


def test_module_forward_preserves_explicit_rotary_embeddings_when_model_opts_in():
    rotary = _TrackingRotary()
    processor = _make_processor(rotary, preserve_explicit_position_embeddings=True)
    attn = _RecordingMetaSelfAttention()
    hidden_states = torch.empty(1, 3, 4, device="meta")
    position_embeddings = (
        torch.empty(1, 3, 4, device="meta"),
        torch.empty(1, 3, 4, device="meta"),
    )

    output = processor._module_forward(
        hidden_states,
        attn,
        {"position_embeddings": position_embeddings},
    )

    assert output.device == torch.device("meta")
    assert attn.position_embeddings is position_embeddings
    assert rotary.calls == []
    assert processor._rotary_cache == {}


def test_refresh_forward_kwargs_uses_device_local_rotary_cache():
    rotary = _TrackingRotary()
    processor = _make_processor(rotary)
    hidden_states = torch.empty(2, 3, 4, device="meta")
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[],
        position_ids=[],
        layer_inputs=[[hidden_states]],
        layer_input_kwargs=[{}],
    )

    processor._refresh_forward_kwargs_from_cache()

    position_ids = processor._module_forward_kwargs["position_ids"]
    position_embeddings = processor._module_forward_kwargs["position_embeddings"]
    cached_rotary = processor._rotary_cache["meta"]

    assert position_ids.device == torch.device("meta")
    assert position_embeddings[0].device == torch.device("meta")
    assert position_embeddings[1].device == torch.device("meta")
    assert rotary.inv_freq.device == torch.device("cpu")
    assert rotary.calls == []
    assert cached_rotary.calls == [
        (torch.device("meta"), torch.device("meta"), torch.device("meta"))
    ]


def test_module_forward_passes_layer_type_to_typed_rotary():
    """Issue #4038: Gemma 3/4 and OLMo 3 rotary need a per-layer-type selector.

    AWQ's scale search used to call `rotary(x, position_ids)` unconditionally,
    so Gemma3RotaryEmbedding raised `TypeError: missing 1 required positional
    argument: 'layer_type'` and every Gemma 3 text model failed to quantize.
    """

    rotary = _LayerTypeTrackingRotary()
    processor = _make_processor(rotary)
    attn = _TypedSelfAttention("layer_type", "full_attention")
    hidden_states = torch.empty(1, 3, 4, device="meta")

    output = processor._module_forward(hidden_states, attn, {})

    assert output.device == torch.device("meta")
    assert processor._rotary_cache["meta"].calls == ["full_attention"]


def test_module_forward_passes_attention_type_to_typed_rotary():
    """OLMo 3 spells the rotary selector `attention_type`."""

    rotary = _AttentionTypeTrackingRotary()
    processor = _make_processor(rotary)
    attn = _TypedSelfAttention("attention_type", "full_attention")
    hidden_states = torch.empty(1, 3, 4, device="meta")

    output = processor._module_forward(hidden_states, attn, {})

    assert output.device == torch.device("meta")
    assert processor._rotary_cache["meta"].calls == ["full_attention"]


def test_module_forward_reads_layer_type_from_nested_self_attn():
    """A later AWQ group can pass the decoder layer, not the attention block."""

    rotary = _LayerTypeTrackingRotary()
    processor = _make_processor(rotary)
    layer = _TypedDecoderLayer("layer_type", "sliding_attention")
    hidden_states = torch.empty(1, 3, 4, device="meta")

    output = processor._module_forward(hidden_states, layer, {})

    assert output.device == torch.device("meta")
    assert processor._rotary_cache["meta"].calls == ["sliding_attention"]


class _StatelessRotary(nn.Module):
    """Rotary with no parameters or buffers, like phi4mm's LongRoPE.

    It derives its frequencies from the input on every call, so it runs on
    whatever device its input uses.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def forward(self, x, position_ids):
        self.calls.append((x.device, position_ids.device))
        frequency = torch.arange(0, 4, device=x.device, dtype=torch.float32)
        angles = position_ids.float()[..., None] * frequency
        return angles.cos(), angles.sin()


def test_module_forward_runs_a_stateless_rotary_on_the_module_device():
    """phi4mm AWQ on CUDA crashed in `apply_rotary_pos_emb` (cuda:0 vs cpu).

    A rotary without tensors has no device of its own. AWQ reported CPU for it,
    moved the accelerator replay input to the CPU, and handed the attention
    CPU cos/sin. `meta` stands in for the accelerator: copying a meta tensor to
    the CPU raises, so this fails on that move without a GPU.
    """

    rotary = _StatelessRotary()
    processor = _make_processor(rotary)
    attn = _MetaSelfAttention()
    hidden_states = torch.empty(2, 3, 4, device="meta")

    output = processor._module_forward(hidden_states, attn, {})

    assert output.device == torch.device("meta")
    assert rotary.calls == [(torch.device("meta"), torch.device("meta"))]
    # Nothing to move, so the root rotary is used as-is instead of a device copy.
    assert processor._rotary_cache == {}


def test_refresh_forward_kwargs_runs_a_stateless_rotary_on_the_input_device():
    rotary = _StatelessRotary()
    processor = _make_processor(rotary)
    hidden_states = torch.empty(2, 3, 4, device="meta")
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[],
        position_ids=[],
        layer_inputs=[[hidden_states]],
        layer_input_kwargs=[{}],
    )

    processor._refresh_forward_kwargs_from_cache()

    position_embeddings = processor._module_forward_kwargs["position_embeddings"]
    assert processor._module_forward_kwargs["position_ids"].device == torch.device("meta")
    assert position_embeddings[0].device == torch.device("meta")
    assert position_embeddings[1].device == torch.device("meta")
    assert rotary.calls == [(torch.device("meta"), torch.device("meta"))]


def test_module_forward_derives_required_seq_len_from_replayed_positions():
    """DeepSeek-VL2's rotary requires the decoder's native ``seq_len`` (#6631).

    The native decoder passes ``max(past + length, int(position_ids.max()) + 1)``.
    A replay of a captured sample can hold positions beyond its activation
    length (left padding or retained rows), so using the activation length
    alone would select a different dynamic-RoPE base than the native forward.
    """

    rotary = _SeqLenTrackingRotary()
    processor = _make_processor(rotary)
    attn = _RecordingSelfAttention()
    hidden_states = torch.randn(1, 5, 4)
    position_ids = torch.tensor([[7, 8, 9, 10, 11]])

    output = processor._module_forward(
        hidden_states,
        attn,
        {"position_ids": position_ids},
    )

    assert output.shape == hidden_states.shape
    assert rotary.calls == [12]
    cos, sin = attn.position_embeddings
    assert cos.shape == (1, 5, 4)
    assert sin.shape == (1, 5, 4)


def test_module_forward_reports_an_underivable_rotary_argument():
    """A required rotary argument with no native source is unsupported replay."""

    processor = _make_processor(_UnderivableRotary())

    with pytest.raises(_AWQScaleGroupError, match="cache_position"):
        processor._module_forward(
            torch.randn(1, 5, 4),
            _RecordingSelfAttention(),
            {},
        )


def test_rotary_replay_plan_is_resolved_once(monkeypatch):
    """The replay must not re-derive the rotary plan for every batch."""

    class _UniqueRotary(nn.Module):
        def forward(self, x, position_ids, seq_len):
            return x, x

    awq_processor._cached_rotary_plan.cache_clear()
    real_signature = inspect.signature
    calls = []

    def counting_signature(target):
        calls.append(target)
        return real_signature(target)

    monkeypatch.setattr(awq_processor.inspect, "signature", counting_signature)
    rotary = _UniqueRotary()

    first = awq_processor._rotary_replay_plan(rotary)
    second = awq_processor._rotary_replay_plan(rotary)

    assert first is second
    assert calls.count(type(rotary).forward) == 1
