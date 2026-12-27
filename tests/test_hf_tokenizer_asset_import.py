# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path


def _run_without_transformers(body, *args):
    script = (
        "import importlib.abc\n"
        "import sys\n"
        "\n"
        "class BlockTransformers(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'transformers' or fullname.startswith('transformers.'):\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "        return None\n"
        "\n"
        "sys.meta_path.insert(0, BlockTransformers())\n"
        f"{body}\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )


def test_hf_tokenizer_assets_import_without_transformers():
    result = _run_without_transformers(
        "from gptqmodel_torch.tokenization import _hf_assets\n"
        "assert callable(_hf_assets.load_provider)"
    )
    assert result.returncode == 0, result.stderr


def test_tokenicer_and_equivalence_load_without_transformers(tmp_path):
    import json

    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "[UNK]": 3, "a": 4, "b": 5, "Ġa": 6, "Ġb": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer", "pad_token": "<pad>"}),
        encoding="utf-8",
    )

    result = _run_without_transformers(
        "import gptqmodel\n"
        "from gptqmodel_torch.tokenization import Tokenicer, register_transformers_equivalent\n"
        "from gptqmodel_torch.tokenization import equivalence, _hf_assets, _tokenizer_classes, legacy\n"
        "class HistoricalTokenizer:\n"
        "    pass\n"
        "register_transformers_equivalent(HistoricalTokenizer, 'LlamaTokenizer')\n"
        "assert equivalence.transformers_class_name(HistoricalTokenizer) == 'LlamaTokenizer'\n"
        "assert callable(_hf_assets.load_provider)\n"
        "assert _tokenizer_classes.tokenizer_class_from_name('Qwen2Tokenizer') is not None\n"
        "assert legacy.legacy_tokenizer_class('BertTokenizer') is not None\n"
        "tokenizer = Tokenicer.load(sys.argv[1])\n"
        "assert type(tokenizer.tokenizer).__module__.startswith('tokenicer.compat.models.')\n"
        "assert tokenizer.tokenizer('a b')['input_ids'] == [4, 5]\n"
        "assert 'transformers' not in sys.modules\n",
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
