# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Defuser-converted vendored MoE experts are deterministic and self-contained.

* Families Defuser replaces at construction time with a routed expert loop
  (``run_routed_experts``) feed each expert its token rows ordered by top-k
  slot, then token. GPT-QModel converts the vendored block after construction,
  and its converted experts must keep that row order: AWQ scale search is
  sensitive to it, so a different order moves expert scales.
* A converted model must unpickle and run in a fresh process, which never ran
  the conversion and so never registered Defuser's ``linear_loop`` experts
  implementation in Transformers' experts registry.
"""

import gc
import hashlib
import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path
from types import MethodType

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from torch import nn

from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.looper_helpers import clone_module_for_devices, release_module_replicas
from tests.test_defuser_vendored_classes import _build, _Definition


@pytest.fixture(autouse=True)
def _pin_eager_torch_ssm_kernels():
    """Run this module's CPU forwards on the Torch SSM/DeltaNet reference.

    ``transformers`` binds ``causal_conv1d``/``mamba_ssm``/``fla`` at import time
    when the distribution is installed, and those implementations are CUDA-only.
    The invariants here feed CPU tensors, so pin the reference kept on
    ``__wrapped__`` (upstream precedent #5537) instead of failing on the device.
    """

    with eager_torch_ssm_kernels():
        yield

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUTED_LOOP_FAMILIES = ("mixtral", "qwen3_moe", "qwen2_moe", "qwen3_next")


@pytest.mark.parametrize("family", ROUTED_LOOP_FAMILIES)
def test_converted_experts_visit_tokens_in_routed_loop_order(family):
    model = _build(family, "gptqmodel.models.ports.native")
    assert _convert_model_with_defuser(_Definition, model, cleanup_original=True)

    calls, rows = [], {}
    hooks = []
    for name, module in model.named_modules():
        if name.endswith(".experts") and "0" in module._modules:
            hooks.append(module.register_forward_pre_hook(
                lambda m, args, name=name: calls.append((name, m.num_experts, args[0].detach(), args[1].detach()))
            ))
            for expert in range(module.num_experts):
                proj = module.get_submodule(f"{expert}.up")
                hooks.append(proj.register_forward_pre_hook(
                    lambda m, args, key=(name, expert): rows.setdefault(key, []).append(args[0].detach())
                ))
    assert hooks

    ids = torch.randint(1, 64, (2, 9), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        model(input_ids=ids)

    assert calls
    for name, num_experts, hidden, top_k_index in calls:
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
        for expert in range(num_experts):
            _, token_idx = torch.where(mask[expert])
            if token_idx.numel() == 0:
                assert (name, expert) not in rows
                continue
            cached = rows[(name, expert)].pop(0)
            assert torch.equal(cached, hidden[token_idx]), (name, expert)


_FRESH_PROCESS = textwrap.dedent(
    """
    import sys, torch
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    assert "linear_loop" not in ALL_EXPERTS_FUNCTIONS
    archive = torch.load(sys.argv[1], weights_only=False)
    with torch.no_grad():
        logits = archive["model"](input_ids=archive["ids"]).logits
    assert torch.equal(logits, archive["logits"]), (logits - archive["logits"]).abs().max()
    # Self-contained: running the model did not need the registry entry.
    assert "linear_loop" not in ALL_EXPERTS_FUNCTIONS
    print("FRESH_PROCESS_OK")
    """
)


@pytest.mark.parametrize("family", ["mixtral", "qwen3_moe", "glm4_moe"])
def test_converted_moe_model_runs_after_unpickling_in_fresh_process(family, tmp_path):
    model = _build(family, "gptqmodel.models.ports.native")
    assert _convert_model_with_defuser(_Definition, model, cleanup_original=True)
    ids = torch.randint(1, 64, (2, 7), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    archive = tmp_path / "model.pt"
    torch.save({"model": model, "ids": ids, "logits": logits}, archive)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(
        [str(REPO_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    ))
    result = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(archive)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600,
    )
    assert result.returncode == 0 and "FRESH_PROCESS_OK" in result.stdout, result.stderr[-4000:]


def _expert_quant_digest(checkpoint: Path) -> str:
    from safetensors.torch import load_file

    tensors = load_file(str(checkpoint / "model.safetensors"))
    digest = hashlib.sha256()
    for key in sorted(tensors):
        if ".experts." in key and key.rsplit(".", 1)[-1] in ("qweight", "qzeros", "scales"):
            digest.update(key.encode())
            digest.update(tensors[key].contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class _RoutedExpert(nn.Module):
    """Adapt a converted ``_ExpertContainer`` to ``run_routed_experts``."""

    def __init__(self, container, act_fn):
        super().__init__()
        self.container = container
        self.act_fn = act_fn

    def forward(self, hidden_states):
        container = self.container
        if hasattr(container, "gate"):
            current = self.act_fn(container.gate(hidden_states)) * container.up(hidden_states)
        else:
            current = self.act_fn(container.up(hidden_states))
        return container.down(current)


def _install_routed_loop_reference(model):
    """Run the converted experts through Defuser's own ``run_routed_experts``.

    ``_routed_experts_forward`` re-implements that loop over the per-expert
    ``_ExpertContainer`` children, which have no ``forward`` of their own.
    Wrapping each container lets the test quantize the same checkpoint with the
    reference loop and compare the two runs on this host.
    """

    from gptqmodel_torch.defusing.modeling.unfused_moe.common import run_routed_experts

    def reference_forward(self, hidden_states, top_k_index, top_k_weights):
        experts = nn.ModuleList(
            [_RoutedExpert(self._modules[str(index)], self.act_fn) for index in range(self.num_experts)]
        )
        return run_routed_experts(experts, hidden_states, top_k_weights, top_k_index, self.num_experts)

    patched = 0
    for name, module in model.named_modules():
        if name.endswith(".experts") and hasattr(module, "num_experts") and "0" in module._modules:
            module.forward = MethodType(reference_forward, module)
            patched += 1
    assert patched, "no converted experts module to compare against the routed loop"


# AWQ's scale search is sensitive to the order in which an expert sees its
# token rows, but the resulting bytes are also a function of the host's CPU
# matmul kernels. The same correct order produced three different digests on
# one host under ATEN_CPU_CAPABILITY=default/avx2/avx512, independent of the
# thread count, so a recorded digest is not portable. Quantize the same
# checkpoint a second time with Defuser's ``run_routed_experts`` installed and
# compare the two runs on the same host instead.
ROUTED_LOOP_FAMILIES = ("mixtral", "qwen3_moe")


def _quantize_expert_checkpoint(source, tokenizer, checkpoint, *, reference):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig
    from gptqmodel.quantization import FORMAT, METHOD
    from tests.test_tiny_moe_quant_smoke import _build_calibration_dataset

    torch.manual_seed(0)
    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), method=METHOD.AWQ, format=FORMAT.GEMM,
        ),
        backend=BACKEND.TORCH,
    )
    if reference:
        _install_routed_loop_reference(model.model)
    model.quantize(
        CalibrationConfig(dataset=_build_calibration_dataset(tokenizer), batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(checkpoint)
    return _expert_quant_digest(checkpoint)


@pytest.mark.cpu
@pytest.mark.slow
@pytest.mark.parametrize("family", ROUTED_LOOP_FAMILIES)
def test_tiny_moe_awq_expert_scales_match_routed_loop_reference(family, tmp_path):
    # Transformers classes only write the reference checkpoint (test oracle).
    from transformers import MixtralConfig, MixtralForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    from tests.test_tiny_moe_quant_smoke import _build_local_tokenizer

    common = {
        "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 4,
        "num_experts_per_tok": 2, "vocab_size": 128, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    }
    torch.manual_seed(0)
    if family == "qwen3_moe":
        native = Qwen3MoeForCausalLM(Qwen3MoeConfig(
            intermediate_size=128, moe_intermediate_size=32, num_experts=4, **common,
        ))
    else:
        native = MixtralForCausalLM(MixtralConfig(intermediate_size=64, num_local_experts=4, **common))
    source = tmp_path / "native"
    native.save_pretrained(source)
    tokenizer = _build_local_tokenizer(source)

    converted = _quantize_expert_checkpoint(source, tokenizer, tmp_path / "converted", reference=False)
    reference = _quantize_expert_checkpoint(source, tokenizer, tmp_path / "reference", reference=True)
    assert converted == reference, (
        "converted expert loop AWQ scales differ from Defuser's run_routed_experts reference "
        f"on this host ({converted} != {reference})"
    )


def test_converted_experts_replica_is_freed_without_a_gc_pass():
    """A discarded replica must not need a cyclic GC pass to be released (#6158).

    ``_bind_converted_experts_forwards`` stores a bound method in
    ``vars(experts)["forward"]``, so the converted module references itself.
    Data-parallel forward replicas inherit that cycle, and dropping a replica
    only removed the dict entry: on the second GPU every finished layer's
    replica (and its weights) stayed alive until a GC pass, which grew cuda:1 by
    several GiB per layer until a MoE quantization ran out of memory.
    """

    model = _build("qwen3_moe", "gptqmodel.models.ports.native")
    assert _convert_model_with_defuser(_Definition, model, cleanup_original=True)
    experts = next(
        module
        for name, module in model.named_modules()
        if name.endswith(".experts")
        and "0" in module._modules
        and isinstance(vars(module).get("forward"), MethodType)
    )

    source_device = next(iter(experts.parameters())).device
    replicas = clone_module_for_devices(experts, [source_device, torch.device("cpu:0")])
    replica = next(module for module in replicas.values() if module is not experts)
    assert isinstance(vars(replica).get("forward"), MethodType)

    gc.collect()
    gc.disable()
    try:
        ref = weakref.ref(replica)
        release_module_replicas(experts, replicas)
        del replica
        assert ref() is None, "a discarded replica is only freed by a cyclic GC pass"
    finally:
        gc.enable()

    # The live converted module keeps its bound forward; only copies are stripped.
    assert isinstance(vars(experts).get("forward"), MethodType)
    assert vars(experts)["forward"].__self__ is experts
