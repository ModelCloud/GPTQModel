# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.falcon_mamba import FalconMambaQModel


def _build_mixer_with_meta_buffers():
    from gptqmodel.models.ports.native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
    from gptqmodel.models.ports.native.falcon_mamba.modeling_falcon_mamba import FalconMambaMixer

    class AlternateMixer(FalconMambaMixer):
        pass

    with torch.device("meta"):
        return AlternateMixer(FalconMambaConfig(hidden_size=4, expand=2, state_size=4), 0)


def test_falcon_mamba_restores_non_persistent_layernorm_weights():
    """5.22 stores {dt,b,c}_layernorm.weight as non-persistent buffers."""

    mixer = _build_mixer_with_meta_buffers()
    model = SimpleNamespace(backbone=SimpleNamespace(layers=[SimpleNamespace(mixer=mixer)]))

    FalconMambaQModel.__new__(FalconMambaQModel)._restore_falcon_mamba_rms_buffers(model)

    assert mixer.dt_layernorm.weight.device.type == "cpu"
    assert mixer.b_layernorm.weight.device.type == "cpu"
    assert mixer.c_layernorm.weight.device.type == "cpu"
    assert torch.equal(mixer.dt_layernorm.weight, torch.ones(8))
    assert torch.equal(mixer.b_layernorm.weight, torch.ones(4))
    assert torch.equal(mixer.c_layernorm.weight, torch.ones(4))
    assert not hasattr(mixer, "b_c_rms")
    assert not hasattr(mixer, "dt_rms")
    mixer.dt_layernorm.weight.zero_()
    FalconMambaQModel.__new__(FalconMambaQModel)._restore_falcon_mamba_rms_buffers(model)
    assert not mixer.dt_layernorm.weight.any()


def test_mup_restore_uses_mixer_configuration_and_preserves_existing_buffers():
    from gptqmodel.models.definitions.falcon_h1 import FalconH1QModel
    from gptqmodel.models.ports.native.falcon_h1.modeling_falcon_h1 import FalconH1Mixer, compute_mup_vector

    class AlternateMixer(FalconH1Mixer):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(mamba_d_ssm=4, mamba_n_groups=1, mamba_d_state=2,
                                          mamba_n_heads=2, ssm_multipliers=[1, 2, 3, 4, 5])
            self.D = nn.Parameter(torch.ones(2))
            self.register_buffer("mup_vector", torch.empty(1, 1, 14, device="meta", dtype=torch.bfloat16),
                                 persistent=False)

    mixer = AlternateMixer()
    unrelated = type("FalconH1Mixer", (nn.Module,), {})()
    model = SimpleNamespace(layers=[SimpleNamespace(mamba=mixer), SimpleNamespace(mamba=unrelated)])
    wrapper = FalconH1QModel.__new__(FalconH1QModel)
    wrapper._restore_falcon_h1_mup_buffers(model)
    torch.testing.assert_close(mixer.mup_vector, compute_mup_vector(mixer.config).bfloat16())
    assert "mup_vector" not in mixer.state_dict()
    assert not hasattr(unrelated, "mup_vector")
    mixer.mup_vector.zero_()
    wrapper._restore_falcon_h1_mup_buffers(model)
    assert not mixer.mup_vector.any()


def test_falcon_mamba_cached_chunks_match_full_forward():
    from gptqmodel.models.ports.native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
    from gptqmodel.models.ports.native.falcon_mamba.modeling_falcon_mamba import FalconMambaForCausalLM

    torch.manual_seed(80)
    model = FalconMambaForCausalLM(FalconMambaConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, state_size=4,
        conv_kernel=4, expand=2,
    )).eval()
    ids = torch.tensor([[3, 8, 6, 9, 10, 14, 21, 8, 9, 12, 31, 29, 17, 11]])

    with torch.inference_mode():
        full = model(ids, use_cache=False).logits
        first = model(ids[:, :8], use_cache=True)
        torch.testing.assert_close(first.logits, full[:, :8], rtol=0, atol=1e-6)

        for start, stop in ((8, 9), (9, 11), (11, 14)):
            chunk = model(ids[:, start:stop], cache=first.cache, use_cache=True)
            torch.testing.assert_close(chunk.logits, full[:, start:stop], rtol=0, atol=1e-6)

        first = model(ids[:, :8], use_cache=True)
        chunk = model(ids[:, 8:13], cache=first.cache, use_cache=True)
        torch.testing.assert_close(chunk.logits, full[:, 8:13], rtol=0, atol=1e-6)
        last = model(ids[:, 13:], cache=first.cache, use_cache=True)
        torch.testing.assert_close(last.logits, full[:, 13:], rtol=0, atol=1e-6)


def test_falcon_mamba_single_row_respects_padding():
    from gptqmodel.models.ports.native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
    from gptqmodel.models.ports.native.falcon_mamba.modeling_falcon_mamba import FalconMambaForCausalLM

    torch.manual_seed(80)
    model = FalconMambaForCausalLM(FalconMambaConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, state_size=4,
        conv_kernel=4, expand=2,
    )).eval()
    ids = torch.tensor([[3, 8, 6, 9, 10, 14], [21, 4, 6, 9, 10, 14]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]]).expand(2, -1)

    with torch.inference_mode():
        batch = model(ids, attention_mask=mask, use_cache=False).logits[:, 2:]
        torch.testing.assert_close(batch[0], batch[1], rtol=0, atol=1e-6)
        for row in range(2):
            single = model(ids[row:row + 1], attention_mask=mask[row:row + 1], use_cache=False).logits
            torch.testing.assert_close(single[0, 2:], batch[row], rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_falcon_mamba_cuda_parallel_scan_matches_sequential_cache(dtype):
    from gptqmodel.models.ports.native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
    from gptqmodel.models.ports.native.falcon_mamba.modeling_falcon_mamba import FalconMambaForCausalLM

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires an NVIDIA CUDA GPU")
    torch.manual_seed(80)
    config = {"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "state_size": 8, "conv_kernel": 4, "expand": 2}
    sequential = FalconMambaForCausalLM(FalconMambaConfig(**config, use_associative_scan=False)).to(
        device="cuda", dtype=dtype
    ).eval()
    parallel = FalconMambaForCausalLM(FalconMambaConfig(**config, use_associative_scan=True)).to(
        device="cuda", dtype=dtype
    ).eval()
    parallel.load_state_dict(sequential.state_dict())
    ids = torch.randint(3, 64, (2, 300), device="cuda")
    options = {"atol": 2e-6, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 2e-3, "rtol": 4e-3}

    with torch.inference_mode():
        reference = sequential(ids, use_cache=False).logits
        torch.testing.assert_close(parallel(ids, use_cache=False).logits, reference, **options)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            prefix = parallel(ids[:, :129], use_cache=True)
        torch.testing.assert_close(prefix.logits, reference[:, :129], **options)
        # The token-by-token reference issues one batched contraction per input token and layer.
        assert not any(event.key == "aten::bmm" for event in profile.key_averages())

        expected_prefix = sequential(ids[:, :129], use_cache=True)
        for start, stop in ((129, 130), (130, 299), (299, 300)):
            expected = sequential(ids[:, start:stop], cache=expected_prefix.cache, use_cache=True)
            actual = parallel(ids[:, start:stop], cache=prefix.cache, use_cache=True)
            torch.testing.assert_close(actual.logits, expected.logits, **options)
            for layer in range(config["num_hidden_layers"]):
                actual_state = actual.cache.get_recurrent_state(layer)
                expected_state = expected.cache.get_recurrent_state(layer)
                torch.testing.assert_close(actual_state, expected_state, **options)
                assert actual_state.untyped_storage().nbytes() == actual_state.numel() * actual_state.element_size()


@pytest.mark.parametrize("scheme", ["random", "constant"])
@pytest.mark.parametrize(
    "missing",
    [
        (),
        ("backbone.layers.0.mixer.A_log",),
        ("backbone.layers.0.mixer.D",),
        ("backbone.layers.0.mixer.dt_proj.weight",),
        ("backbone.layers.0.mixer.dt_proj.bias",),
        ("backbone.layers.0.mixer.A_log", "backbone.layers.0.mixer.dt_proj.weight"),
        ("backbone.layers.0.mixer.A_log", "backbone.layers.0.mixer.dt_proj.bias"),
    ],
    ids=[
        "full",
        "missing-A_log",
        "missing-D",
        "missing-dt_weight",
        "missing-dt_bias",
        "missing-A_log-and-dt_weight",
        "missing-A_log-and-dt_bias",
    ],
)
def test_falcon_mamba_partial_checkpoint_preserves_supplied_mixer_slots(tmp_path, scheme, missing):
    from gptqmodel.models.ports.native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
    from gptqmodel.models.ports.native.falcon_mamba.modeling_falcon_mamba import FalconMambaForCausalLM

    torch.manual_seed(80)
    config = FalconMambaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        state_size=4,
        conv_kernel=4,
        expand=2,
        time_step_init_scheme=scheme,
    )
    model = FalconMambaForCausalLM(config).eval()
    mixer = model.backbone.layers[0].mixer
    with torch.no_grad():
        mixer.A_log.fill_(-3.0)
        mixer.D.fill_(2.0)
        mixer.dt_proj.weight.fill_(0.125)
        mixer.dt_proj.bias.fill_(0.75)

    state = dict(model.state_dict())
    for name in missing:
        del state[name]
    model.save(tmp_path, state_dict=state)

    loaded = FalconMambaForCausalLM.load(tmp_path).eval()
    loaded_state = loaded.state_dict()

    for name, value in state.items():
        torch.testing.assert_close(loaded_state[name], value, atol=0, rtol=0)

    if "backbone.layers.0.mixer.A_log" in missing:
        expected = torch.arange(1, config.state_size + 1, dtype=torch.float32).log()
        expected = expected.repeat(config.intermediate_size, 1)
        torch.testing.assert_close(
            loaded_state["backbone.layers.0.mixer.A_log"], expected, atol=0, rtol=0
        )
    if "backbone.layers.0.mixer.D" in missing:
        expected = torch.ones(config.intermediate_size)
        torch.testing.assert_close(
            loaded_state["backbone.layers.0.mixer.D"], expected, atol=0, rtol=0
        )
    if "backbone.layers.0.mixer.dt_proj.weight" in missing:
        weight = loaded_state["backbone.layers.0.mixer.dt_proj.weight"]
        scale = config.time_step_scale * config.time_step_rank**-0.5
        if scheme == "constant":
            torch.testing.assert_close(weight, torch.full_like(weight, scale), atol=0, rtol=0)
        else:
            assert weight.abs().max().item() <= scale
            assert torch.unique(weight).numel() > 1
    if "backbone.layers.0.mixer.dt_proj.bias" in missing:
        bias = loaded_state["backbone.layers.0.mixer.dt_proj.bias"]
        time_step = torch.nn.functional.softplus(bias)
        assert torch.isfinite(bias).all()
        assert (time_step >= config.time_step_floor - 1e-7).all()
        assert (time_step <= config.time_step_max + 1e-6).all()
