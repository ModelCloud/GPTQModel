# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Core dependency isolation and actual optional-vision failure boundaries."""

import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
ABSENT_VISION = """
import importlib.abc
import importlib.util
import sys

blocked = set(sys.argv[1].split(','))
original_find_spec = importlib.util.find_spec

def find_spec(name, *args, **kwargs):
    if name.split('.')[0] in blocked:
        return None
    return original_find_spec(name, *args, **kwargs)

class MissingVision(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in blocked:
            raise ModuleNotFoundError(f'No module named {root!r}', name=root)

importlib.util.find_spec = find_spec
sys.meta_path.insert(0, MissingVision())
"""


def _run(source, blocked="timm,torchvision"):
    result = subprocess.run(
        [sys.executable, "-s", "-c", ABSENT_VISION + "\n" + textwrap.dedent(source), blocked],
        cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_requirements_do_not_install_vision_backends():
    core = [Requirement(line.strip()) for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    assert not {"pillow", "requests", "timm", "torchvision", "einops"}.intersection(req.name.lower() for req in core)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = project["project"]["optional-dependencies"]
    assert all(Requirement(item).name.lower() != "timm" for group in extras.values() for item in group)
    assert {"requests>=2.34.2", "pillow>=13.0.0", "torchvision>=0.29.2", "einops>=0.8.1"} <= set(extras["media"])


def test_core_import_and_real_cpu_text_forward_without_vision_backends():
    _run("""
        import torch
        from gptqmodel import GPTQModel
        from gptqmodel.models.definitions.internlm import InternLMQModel
        from gptqmodel.models.ports.internlm.configuration_internlm import InternLMConfig

        torch.set_num_threads(1)
        config = InternLMConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2,
                                max_position_embeddings=32, attn_implementation='eager')
        model = InternLMQModel.loader.build(config).eval()
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([[1, 2, 3]])).logits
        assert logits.shape == (1, 3, 32)
        assert torch.isfinite(logits).all()
        assert not blocked.intersection(name.split('.')[0] for name in sys.modules)
    """, blocked="PIL,timm,torchvision")


@pytest.mark.parametrize("source", [
    "from gptqmodel.utils.image import fetch_image; fetch_image({'image': 'local.png'})",
    "from gptqmodel.utils.image import load_image_from_url; load_image_from_url('https://example.invalid/image')",
    "from gptqmodel.models.definitions.deepseek_vl_v2 import DeepSeekVLV2QModel; DeepSeekVLV2QModel.loader.load_processor('.')",
], ids=["local", "remote", "deepseek_processor"])
def test_missing_pillow_at_image_boundary(source):
    _missing_boundary(source, "PIL,timm,torchvision")


def test_lazy_port_imports_do_not_require_vision_backends():
    _run("""
        import importlib
        for suffix in (
            'deepseek_vl_v2.processing_deepseek_vl_v2',
            'interns1.modeling_interns1',
            'minicpmv.modeling_minicpmv',
            'llava_qwen2.vision',
            'openvla.modeling_prismatic',
            'openvla.processing_prismatic',
            'zdtaichu5.modeling',
        ):
            importlib.import_module('gptqmodel.models.ports.' + suffix)
        assert not blocked.intersection(name.split('.')[0] for name in sys.modules)
    """)


BOUNDARIES = [
    ("deepseek_vl_v2.siglip_vit", """
from gptqmodel.models.ports.deepseek_vl_v2.siglip_vit import VisionTransformer
vision = VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=1, num_heads=2, num_classes=3)
assert torch.isfinite(vision.eval()(torch.randn(1, 3, 16, 16))).all()
"""),
    ("llava_qwen2.fastvit", "from gptqmodel.models.ports.llava_qwen2.vision import MCi; MCi(dict(layers=[1]*5, embed_dims=[16,16,16,32,32], mlp_ratios=[2]*5)).eval()(torch.ones(1,3,64,64))"),
    ("openvla.backbone", "from tests.test_openvla_local_port import _model, _pixels; model = _model(); model.vision_backbone(_pixels(model.config))"),
    ("zdtaichu5.cradio", "import importlib; importlib.import_module('gptqmodel.models.ports.zdtaichu5.cradio_model')"),
    ("interns1.droppath", "from gptqmodel.models.ports.interns1.modeling_interns1 import DropPath; DropPath(0.5)(torch.ones(2, 3))"),
    ("minicpmv.legacy", """
from gptqmodel.models.ports.minicpmv.configuration_minicpm import MiniCPMVConfig
from gptqmodel.models.ports.minicpmv.modeling_minicpmv import MiniCPMV
config = MiniCPMVConfig(version=1.0, vocab_size=32, hidden_size=128, intermediate_size=256,
                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                       head_dim=64, max_position_embeddings=32)
with torch.device("meta"):
    MiniCPMV(config)
"""),
    ("gemma3n.imagenet_labels", """
from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nVisionConfig
Gemma3nVisionConfig.from_dict({})
config = Gemma3nVisionConfig.from_dict({"label_names": ["cat", "dog"]})
assert config.id2label == {0: "cat", 1: "dog"}
"""),
    ("timm_wrapper.imagenet_labels", """
from gptqmodel.models.ports.native.timm_wrapper.configuration_timm_wrapper import TimmWrapperConfig
TimmWrapperConfig.from_dict({})
config = TimmWrapperConfig.from_dict({"num_classes": 1000})
assert len(config.id2label) == 1000 and config.id2label[0] == "tench"
"""),
]


@pytest.mark.parametrize("name,source", BOUNDARIES, ids=[item[0] for item in BOUNDARIES])
def test_native_vision_boundary_without_timm(name, source):
    _run("import torch\n" + source + "\nassert 'timm' not in sys.modules", blocked="timm")


def _missing_boundary(source, blocked):
    _run("import torch\ntry:\n" + textwrap.indent(source, "    ") + """
except ImportError as exc:
    assert "pip install" in str(exc), str(exc)
    assert "gptqmodel[media]" in str(exc), str(exc)
    assert exc.__cause__ is not None
    if "PIL" in blocked:
        assert exc.__cause__.name == "PIL"
else:
    raise AssertionError('The missing dependency boundary was not reached')
""", blocked=blocked)


@pytest.mark.parametrize("name,source", [
    ("deepseek_vl_v2.processor", "from gptqmodel.models.ports.deepseek_vl_v2.processing_deepseek_vl_v2 import ImageTransform; ImageTransform()"),
    ("openvla.processor", "from PIL import Image; from gptqmodel.models.ports.openvla.processing_prismatic import PrismaticImageProcessor; PrismaticImageProcessor().apply_transform(Image.new('RGB', (4, 4)))"),
], ids=["deepseek_vl_v2.processor", "openvla.processor"])
def test_missing_torchvision_at_processor_boundary(name, source):
    _missing_boundary(source, "torchvision")


def test_interns1_inference_without_timm():
    _run("""
        import torch
        from gptqmodel.models.ports.interns1.modeling_interns1 import DropPath
        hidden = torch.ones(2, 3)
        assert DropPath(0).train()(hidden) is hidden
        assert DropPath(0.5).eval()(hidden) is hidden
        assert 'timm' not in sys.modules
    """)


def test_registered_loaders_resolve_without_vision_backends():
    # `GPTQModel.load` resolves a definition's config and model classes before
    # any image is seen. Without the `media` extra that must either work or stop
    # at a documented install hint, never at `None.BICUBIC` or a bare
    # `No module named 'PIL'` from an eagerly imported processor.
    _run("""
        import importlib
        from gptqmodel.models.auto import MODEL_MAP
        from gptqmodel.models.local import LocalModelLoader

        resolved, failures = 0, []
        for model_type, definition in sorted(MODEL_MAP.items()):
            loader = getattr(definition, 'loader', None)
            if not isinstance(loader, LocalModelLoader):
                continue
            for path in (loader.config_class, loader.model_class):
                module, _, name = path.rpartition('.')
                try:
                    getattr(importlib.import_module(module), name)
                    resolved += 1
                except ImportError as exc:
                    if "gptqmodel[media]" not in str(exc):
                        failures.append(f"{model_type}: {path}: {type(exc).__name__}: {exc}")
                except Exception as exc:
                    failures.append(f"{model_type}: {path}: {type(exc).__name__}: {exc}")
        assert resolved > 400, resolved
        assert not failures, chr(10).join(failures)
    """, blocked="PIL,timm,torchvision")


def test_resampling_names_resolve_without_pillow_and_match_pillow():
    pil_image = pytest.importorskip("PIL.Image")
    # Class defaults such as `resample = PILImageResampling.BICUBIC` must keep
    # Pillow's values, so a saved config means the same filter either way.
    expected = {member.name: int(member) for member in pil_image.Resampling}
    _run(f"""
        from gptqmodel.models.ports.runtime.image_utils import PILImageResampling
        from gptqmodel.models.ports.pi05.processing_pi05 import PI05ImageProcessor

        assert {{m.name: int(m) for m in PILImageResampling}} == {expected!r}
        assert PI05ImageProcessor.resample == {int(pil_image.Resampling.BICUBIC)}
        assert 'PIL' not in sys.modules
    """, blocked="PIL,timm,torchvision")


def test_runtime_has_no_external_timm_imports():
    """A local install must not hide an accidental runtime dependency."""
    import ast

    violations = []
    for package in ("gptqmodel", "gptqmodel_torch"):
        for path in (ROOT / package).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "timm" not in source:
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                if any(name.partition(".")[0] == "timm" for name in names):
                    violations.append((path.relative_to(ROOT), node.lineno))
    assert not violations
