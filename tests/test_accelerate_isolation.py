# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""In a GPT-QModel process Transformers neither imports nor calls Accelerate.

Each case runs in a fresh interpreter, because the isolation is installed by
``import gptqmodel`` and the point is what happens to Transformers afterwards.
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
def test_transformers_never_imports_accelerate_in_a_gptqmodel_process():
    result = _run(
        """
        import gptqmodel
        import transformers
        from transformers import modeling_utils
        from transformers.generation import utils as generation_utils
        from transformers.utils import is_accelerate_available
        from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module
        """,
        _TINY_LLAMA,
        """
        result = {
            "accelerate_imported": "accelerate" in sys.modules,
            "available": is_accelerate_available(),
            "modeling_hook": modeling_utils.add_hook_to_module is add_hook_to_module,
            "generation_hook_cls": generation_utils.AlignDevicesHook is AlignDevicesHook,
            "generation_add": generation_utils.add_hook_to_module is add_hook_to_module,
        }
        """
    )
    assert result == {
        "accelerate_imported": False,
        "available": False,
        "modeling_hook": True,
        "generation_hook_cls": True,
        "generation_add": True,
    }


def test_resize_token_embeddings_keeps_gptqmodel_hook_without_accelerate():
    result = _run(
        """
        import gptqmodel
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
            "hook": type(getattr(new, "_hf_hook", None)).__name__,
            "logits": list(out.shape),
            "accelerate_imported": "accelerate" in sys.modules,
        }
        """
    )
    assert result == {"rows": 40, "hook": "AlignDevicesHook", "logits": [1, 3, 40], "accelerate_imported": False}


def test_gguf_load_is_not_refused_for_missing_accelerate(tmp_path):
    missing = tmp_path / "absent"
    result = _run(
        f"""
        sys.modules["accelerate"] = None  # the shipped case: Accelerate not installed
        import gptqmodel, transformers
        try:
            transformers.LlamaForCausalLM.from_pretrained({str(missing)!r}, gguf_file="model.gguf")
            message = ""
        except Exception as exc:
            message = str(exc)
        result = {{"message": message}}
        """
    )
    assert result["message"], "loading a missing GGUF must still fail"
    assert "accelerate" not in result["message"].lower(), result["message"]


def test_unwrap_model_uses_gptqmodel_unwrapping():
    result = _run(
        """
        import torch, gptqmodel
        from transformers.modeling_utils import unwrap_model
        inner = torch.nn.Linear(2, 2)
        wrapped = torch.nn.DataParallel(torch.nn.DataParallel(inner))
        result = {"same": unwrap_model(wrapped) is inner, "compiled": unwrap_model(torch.compile(inner)) is inner}
        """
    )
    assert result == {"same": True, "compiled": True}


def test_device_map_is_rejected_by_transformers_in_a_gptqmodel_process(tmp_path):
    result = _run(
        """
        import gptqmodel
        """,
        _TINY_LLAMA,
        f"""
        model.save_pretrained({str(tmp_path)!r})
        try:
            transformers.LlamaForCausalLM.from_pretrained({str(tmp_path)!r}, device_map="cpu")
            message = ""
        except ValueError as exc:
            message = str(exc)
        result = {{"message": message, "accelerate_imported": "accelerate" in sys.modules}}
        """
    )
    assert "requires `accelerate`" in result["message"]
    assert result["accelerate_imported"] is False


@pytest.mark.skipif(not ACCELERATE_INSTALLED, reason="only meaningful when Accelerate is installed")
def test_isolation_rebinds_when_transformers_was_imported_first():
    result = _run(
        """
        import transformers.modeling_utils as modeling_utils  # imports Accelerate (installed)
        before = "accelerate" in sys.modules
        import gptqmodel
        from gptqmodel.weight_loader import add_hook_to_module
        from transformers.utils import is_accelerate_available
        result = {
            "imported_before": before,
            "available": is_accelerate_available(),
            "modeling_hook": modeling_utils.add_hook_to_module is add_hook_to_module,
        }
        """
    )
    assert result == {"imported_before": True, "available": False, "modeling_hook": True}


@pytest.mark.parametrize(
    "placement_kwargs",
    [
        {"device_map": "cpu"},
        {"device_map": "auto", "max_memory": {"cpu": "4GiB"}},
        {"device_map": {"": "cpu"}, "offload_folder": "offload"},
    ],
    ids=["device_map", "max_memory", "offload_folder"],
)
def test_plain_transformers_device_map_on_a_gptqmodel_checkpoint_raises(tmp_path, placement_kwargs):
    """Documented breaking behavior (#6471): strict everywhere.

    In a process that imported GPT-QModel, Transformers behaves as if
    Accelerate were not installed, so loading a GPT-QModel checkpoint through
    plain Transformers with ``device_map`` / ``max_memory`` / ``offload_folder``
    raises Transformers' own "requires `accelerate`" error. The supported path
    is ``GPTQModel.load(..., placement=...)``.
    """

    from tests.test_checkpoint_interop_4053 import _build_gptq_v1_checkpoint

    checkpoint = tmp_path / "gptq"
    _build_gptq_v1_checkpoint(str(checkpoint))
    kwargs = dict(placement_kwargs)
    if "offload_folder" in kwargs:
        kwargs["offload_folder"] = str(tmp_path / kwargs["offload_folder"])
    result = _run(
        f"""
        import gptqmodel, transformers
        try:
            transformers.AutoModelForCausalLM.from_pretrained({str(checkpoint)!r}, **{kwargs!r})
            message = ""
        except ValueError as exc:
            message = str(exc)
        result = {{"message": message, "accelerate_imported": "accelerate" in sys.modules}}
        """
    )
    assert "requires `accelerate`" in result["message"], result["message"]
    assert result["accelerate_imported"] is False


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
    of a GPT-QModel model failed. The loading path must stay isolated.
    """

    first = "import gptqmodel" if order == "gptqmodel_first" else "import transformers.trainer"
    result = _run(
        f"""
        {first}
        import gptqmodel
        OUT = {str(tmp_path / "out")!r}
        """,
        _TINY_LLAMA,
        _TRAIN_TWO_STEPS,
        f"""
        from transformers import modeling_utils
        from transformers.utils import is_accelerate_available
        from gptqmodel.weight_loader import add_hook_to_module
        model.save_pretrained({str(tmp_path / "ckpt")!r})
        try:
            transformers.LlamaForCausalLM.from_pretrained({str(tmp_path / "ckpt")!r}, device_map="cpu")
            refused = ""
        except ValueError as exc:
            refused = str(exc)
        result = {{
            "trained": loss > 0,
            "loading_path_sees_accelerate": is_accelerate_available(),
            "modeling_hook": modeling_utils.add_hook_to_module is add_hook_to_module,
            "device_map_refused": "requires `accelerate`" in refused,
        }}
        """,
    )
    assert result == {
        "trained": True,
        "loading_path_sees_accelerate": False,
        "modeling_hook": True,
        "device_map_refused": True,
    }
