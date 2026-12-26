# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel's calls into Transformers never reach Accelerate; everything else does.

The isolation is scoped (``gptqmodel._accelerate_isolation.isolated``): inside a
GPT-QModel entry point Transformers sees no Accelerate, outside it Transformers,
Optimum, PEFT and the ``Trainer`` behave exactly as upstream (#6471, #6499).

Each case runs in a fresh interpreter, because the isolation is installed by
``hf_compat.enable(transformers)`` and the point is what happens to Transformers afterwards.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


_REPO = Path(__file__).resolve().parents[1]
ACCELERATE_INSTALLED = importlib.util.find_spec("accelerate") is not None
OPTIMUM_INSTALLED = importlib.util.find_spec("optimum") is not None


def _run(*parts: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_REPO), env.get("PYTHONPATH")]))
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    body = "\n".join(textwrap.dedent(part) for part in parts)
    script = "import json, sys\n" + body + "\nprint('RESULT=' + json.dumps(result))\n"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(line for line in proc.stdout.splitlines()[::-1] if line.startswith("RESULT="))
    return json.loads(line[len("RESULT="):])


_TINY_LLAMA = """
import torch, transformers
cfg = transformers.LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                               num_attention_heads=2, num_key_value_heads=2)
model = transformers.LlamaForCausalLM(cfg)
"""



@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="only meaningful when Accelerate is installed")
def test_accelerate_is_hidden_only_inside_gptqmodel_calls():
    result = _run(
        """
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated, is_isolated
        from transformers import modeling_utils
        from transformers.integrations import accelerate as hf_accelerate
        from transformers.utils import is_accelerate_available
        outside = is_accelerate_available()
        with isolated():
            inside = is_accelerate_available()
            nested = is_isolated()
            modeling_inside = modeling_utils.is_accelerate_available()
        result = {
            "outside": outside,
            "inside": inside,
            "nested": nested,
            "after": is_accelerate_available(),
            "modeling_inside": modeling_inside,
            "hf_accelerate_dispatch_bound": hasattr(hf_accelerate, "dispatch_model"),
        }
        """
    )
    assert result == {
        "outside": True,
        "inside": False,
        "nested": True,
        "after": True,
        "modeling_inside": True,
        "hf_accelerate_dispatch_bound": True,
    }


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="only meaningful when Accelerate is installed")
def test_add_hook_to_module_dispatches_by_hook_type():
    result = _run(
        """
        import torch
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        import accelerate.hooks as acc_hooks
        from transformers import modeling_utils
        from transformers.generation import utils as generation_utils
        from gptqmodel._accelerate_isolation import isolated
        from gptqmodel.weight_loader import AlignDevicesHook
        ours, theirs = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        modeling_utils.add_hook_to_module(ours, AlignDevicesHook(execution_device="cpu", io_same_device=True))
        modeling_utils.add_hook_to_module(theirs, acc_hooks.AlignDevicesHook(execution_device="cpu", io_same_device=True))
        with isolated():
            built_inside = type(generation_utils.AlignDevicesHook(io_same_device=True)).__module__
        built_outside = type(generation_utils.AlignDevicesHook(io_same_device=True)).__module__
        x = torch.ones(1, 2)
        result = {
            "ours": type(ours._hf_hook).__module__,
            "theirs": type(theirs._hf_hook).__module__,
            "forward": bool(torch.isfinite(ours(x)).all() and torch.isfinite(theirs(x)).all()),
            "built_inside": built_inside,
            "built_outside": built_outside,
        }
        """
    )
    assert result == {
        "ours": "gptqmodel.weight_loader.hooks",
        "theirs": "accelerate.hooks",
        "forward": True,
        "built_inside": "gptqmodel.weight_loader.hooks",
        "built_outside": "accelerate.hooks",
    }


def test_resize_token_embeddings_keeps_gptqmodel_hook():
    result = _run(
        """
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module
        """,
        _TINY_LLAMA,
        """
        embed = model.get_input_embeddings()
        add_hook_to_module(embed, AlignDevicesHook(execution_device="cpu", io_same_device=True))
        model.resize_token_embeddings(40)
        new = model.get_input_embeddings()
        out = model(torch.tensor([[1, 2, 39]])).logits
        result = {
            "rows": new.weight.shape[0],
            "hook": type(getattr(new, "_hf_hook", None)).__module__,
            "logits": list(out.shape),
        }
        """
    )
    assert result == {"rows": 40, "hook": "gptqmodel.weight_loader.hooks", "logits": [1, 3, 40]}


def test_gguf_load_inside_gptqmodel_calls_is_not_refused_for_missing_accelerate(tmp_path):
    missing = tmp_path / "absent"
    result = _run(
        f"""
        sys.modules["accelerate"] = None  # the shipped case: Accelerate not installed
        import gptqmodel, transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated
        try:
            with isolated():
                transformers.LlamaForCausalLM.from_pretrained({str(missing)!r}, gguf_file="model.gguf")
            message = ""
        except Exception as exc:
            message = str(exc)
        result = {{"message": message}}
        """
    )
    assert result["message"], "loading a missing GGUF must still fail"
    assert "accelerate" not in result["message"].lower(), result["message"]


def test_unwrap_model_inside_gptqmodel_calls_uses_gptqmodel_unwrapping():
    result = _run(
        """
        import torch, gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated
        from transformers.modeling_utils import unwrap_model
        inner = torch.nn.Linear(2, 2)
        wrapped = torch.nn.DataParallel(torch.nn.DataParallel(inner))
        with isolated():
            result = {"same": unwrap_model(wrapped) is inner, "compiled": unwrap_model(torch.compile(inner)) is inner}
        """
    )
    assert result == {"same": True, "compiled": True}


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="device_map needs Accelerate")
def test_device_map_is_upstream_outside_and_refused_inside_gptqmodel_calls(tmp_path):
    result = _run(
        """
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated
        """,
        _TINY_LLAMA,
        f"""
        model.save_pretrained({str(tmp_path)!r})
        plain = transformers.LlamaForCausalLM.from_pretrained({str(tmp_path)!r}, device_map="cpu")
        try:
            with isolated():
                transformers.LlamaForCausalLM.from_pretrained({str(tmp_path)!r}, device_map="cpu")
            message = ""
        except ValueError as exc:
            message = str(exc)
        result = {{"plain_loaded": plain.device.type, "inside": message}}
        """
    )
    assert result["plain_loaded"] == "cpu"
    assert "requires `accelerate`" in result["inside"]


def test_none_placement_kwargs_are_not_accelerate_requests():
    """Wrappers pass their default ``device_map=None`` through unconditionally."""

    from gptqmodel.models.loader import _reject_accelerate_placement_kwargs

    kwargs = {
        "device_map": None,
        "max_memory": None,
        "offload_folder": None,
        "offload_buffers": None,
    }
    _reject_accelerate_placement_kwargs("GPTQModel.load", kwargs)
    assert kwargs == {}

    for name, value in (
        ("device_map", "auto"),
        ("max_memory", {"cpu": "1GiB"}),
        ("offload_folder", "/tmp/offload"),
        ("offload_buffers", True),
    ):
        with pytest.raises(TypeError, match=name):
            _reject_accelerate_placement_kwargs("GPTQModel.load", {name: value})


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="only meaningful when Accelerate is installed")
def test_transformers_module_first_imported_inside_the_scope_keeps_its_accelerate_bindings():
    """A lazily imported module must bind what an unscoped import binds.

    Otherwise a GPT-QModel call that happens to import, say, a model file would
    leave that module without ``add_hook_to_module`` for later plain use.
    """

    result = _run(
        """
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated
        assert "transformers.models.gemma4.modeling_gemma4" not in sys.modules
        with isolated():
            import transformers.models.gemma4.modeling_gemma4 as gemma4
        result = {"bound": hasattr(gemma4, "add_hook_to_module")}
        """
    )
    assert result == {"bound": True}


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="only meaningful when Accelerate is installed")
def test_isolation_rebinds_when_transformers_was_imported_first():
    result = _run(
        """
        import transformers.modeling_utils as modeling_utils  # imports Accelerate (installed)
        before = "accelerate" in sys.modules
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        from gptqmodel._accelerate_isolation import isolated
        from transformers.utils import is_accelerate_available
        with isolated():
            inside = is_accelerate_available()
        result = {
            "imported_before": before,
            "outside": is_accelerate_available(),
            "inside": inside,
            "modeling_inside": None,
        }
        with isolated():
            result["modeling_inside"] = modeling_utils.is_accelerate_available()
        """
    )
    assert result == {"imported_before": True, "outside": True, "inside": False, "modeling_inside": True}


@pytest.mark.skipif(not (ACCELERATE_INSTALLED and OPTIMUM_INSTALLED), reason="the HF GPTQ path needs Optimum and Accelerate")
@pytest.mark.parametrize("order", ["gptqmodel_first", "transformers_only"])
def test_plain_transformers_device_map_loads_a_gptqmodel_checkpoint(tmp_path, order):
    """Plain Transformers + Optimum keep upstream ``device_map`` dispatch (#6499).

    Optimum and PEFT drive GPT-QModel kernels through the HF bridge with
    Accelerate placing the model; that must keep working whether or not the
    user imported GPT-QModel first.
    """

    from tests.test_checkpoint_interop_4053 import _build_gptq_v1_checkpoint

    checkpoint = tmp_path / "gptq"
    _build_gptq_v1_checkpoint(str(checkpoint))
    config = json.loads((checkpoint / "config.json").read_text())
    config["quantization_config"] = json.loads((checkpoint / "quantize_config.json").read_text())
    (checkpoint / "config.json").write_text(json.dumps(config))
    first = "import gptqmodel" if order == "gptqmodel_first" else ""
    result = _run(
        f"""
        {first}
        import transformers
        model = transformers.AutoModelForCausalLM.from_pretrained({str(checkpoint)!r}, device_map="cpu")
        qlinear = sorted({{type(m).__name__ for m in model.modules() if hasattr(m, "qweight")}})
        result = {{"device": model.device.type, "quantized_layers": bool(qlinear)}}
        """
    )
    assert result == {"device": "cpu", "quantized_layers": True}


_TRAIN_TWO_STEPS = """
from transformers import Trainer, TrainingArguments
data = [{"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([1, 2, 3, 4])}] * 4
args = TrainingArguments(output_dir=OUT, per_device_train_batch_size=2, max_steps=2, report_to=[], use_cpu=True)
loss = Trainer(model=model, args=args, train_dataset=data).train().training_loss
"""


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="the Trainer requires Accelerate")
@pytest.mark.parametrize("order", ["gptqmodel_first", "trainer_first"])
def test_transformers_trainer_still_trains_in_a_gptqmodel_process(tmp_path, order):
    """Training is not a loading path: the Trainer needs Accelerate and gets it.

    Importing GPT-QModel used to hide Accelerate from the whole of Transformers,
    so ``TrainingArguments`` raised "requires accelerate" and PEFT fine-tuning
    of a GPT-QModel model failed. GPT-QModel's own calls stay isolated.
    """

    first = "import gptqmodel" if order == "gptqmodel_first" else "import transformers.trainer"
    result = _run(
        f"""
        {first}
        import gptqmodel
        import transformers
        from gptqmodel import hf_compat
        hf_compat.enable(transformers)
        OUT = {str(tmp_path / "out")!r}
        """,
        _TINY_LLAMA,
        _TRAIN_TWO_STEPS,
        """
        from transformers.utils import is_accelerate_available
        from gptqmodel._accelerate_isolation import isolated
        with isolated():
            gptqmodel_calls_see_accelerate = is_accelerate_available()
        result = {
            "trained": loss > 0,
            "gptqmodel_calls_see_accelerate": gptqmodel_calls_see_accelerate,
        }
        """,
    )
    assert result == {"trained": True, "gptqmodel_calls_see_accelerate": False}
