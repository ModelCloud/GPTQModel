# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

from gptqmodel_torch.tokenization.tokenicer import Tokenicer


def test_remote_declared_tokenizer_class_uses_package_metadata(monkeypatch, tmp_path):
    metadata = tmp_path / "tokenizer_config.json"
    metadata.write_text(json.dumps({"tokenizer_class": "LlamaTokenizerFast"}))
    calls = []

    def download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        return str(metadata)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(
        "transformers.models.auto.tokenization_auto.get_tokenizer_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("remote tokenizer metadata must use the package resolver")
        ),
    )

    assert Tokenicer._declared_tokenizer_class("org/model") == "LlamaTokenizerFast"
    assert calls == [("org/model", "tokenizer_config.json", {})]
