# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from pathlib import Path

import pytest

from gptqmodel.models.auto import MODEL_MAP


@pytest.mark.parametrize("document", ["README.md", "docs/supported-models.md"])
def test_supported_models_table_lists_each_registered_type_once(document):
    docs = Path(__file__).resolve().parents[2] / document
    table = docs.read_text().split("<!-- model-types:start -->", 1)[1].split("<!-- model-types:end -->", 1)[0]
    counts = Counter()
    for row in table.splitlines():
        if row.startswith("| ") and not row.startswith("| Model family |"):
            model_types = row.strip("|").split("|")[-1]
            counts.update(model_types.split("`")[1::2])
    assert counts == Counter(MODEL_MAP.keys())
