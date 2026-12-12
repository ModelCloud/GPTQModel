# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regressions for latent defects found by the bug-class static-analysis rules."""

import ast
import inspect
import logging
import textwrap
import types

from torch import nn

from gptqmodel.models.ports.deepseek_vl_v2.siglip_vit import VisionTransformer
from gptqmodel.models.ports.interns1.configuration_interns1 import InternS1VisionConfig
from gptqmodel.models.ports.minicpm_o import modeling_minicpmo, modeling_minicpmo_26
from gptqmodel.models.ports.native.codegen.tokenization_codegen import CodeGenTokenizer
from gptqmodel.nn_modules.hooked_linear import HookedLinear, replace_module_with_hooked_tree


def test_hooked_tree_wildcard_does_not_traverse_non_digit_child_names():
    """A list tree wildcard (`#`) must only follow digit-named children.

    ``name.isdigit`` was a bound method (always truthy), so a non-digit child
    name was treated as a digit and the ``#`` subtree was applied to it.
    """

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(nn.Linear(4, 4))

    model = Wrapper()
    replace_module_with_hooked_tree(model, tree=[{"#": ("0",)}])

    assert type(model.block[0]) is nn.Linear
    assert not isinstance(model.block[0], HookedLinear)


def test_hooked_tree_wildcard_still_follows_digit_child_names():
    model = nn.Module()
    block = nn.Sequential(nn.Linear(4, 4))
    model.add_module("0", block)

    replace_module_with_hooked_tree(model, tree=[{"#": ("0",)}])

    assert isinstance(block[0], HookedLinear)


def test_interns1_vision_config_does_not_share_mutable_defaults():
    first = InternS1VisionConfig()
    second = InternS1VisionConfig()

    first.image_size.append(1024)
    first.patch_size.append(32)

    assert second.image_size == [448, 448]
    assert second.patch_size == [14, 14]
    assert InternS1VisionConfig(image_size=448).image_size == [448, 448]
    assert InternS1VisionConfig(patch_size=14).patch_size == [14, 14]


def test_streaming_prefill_invalid_content_log_record_is_formattable(caplog):
    """``logger.error("Invalid content type:", c)`` drops the value and makes
    ``LogRecord.getMessage()`` raise ``TypeError`` while the record is emitted."""

    model = types.SimpleNamespace(session_id=None)
    with caplog.at_level(logging.ERROR, logger=modeling_minicpmo_26.__name__):
        try:
            modeling_minicpmo_26.MiniCPMO26.streaming_prefill(
                model,
                "session",
                [{"role": "user", "content": [object()]}],
                tokenizer=None,
            )
        except Exception:
            # The method cannot finish without a real tokenizer/model; only the
            # log record emitted before that failure matters here.
            pass

    records = [record for record in caplog.records if record.name == modeling_minicpmo_26.__name__]
    assert records
    for record in records:
        assert "Invalid content type" in record.getMessage()


def test_audio_embedding_streaming_return_is_outside_the_batch_loop():
    """The unconditional ``return`` was indented inside the batch loop, so the
    loop could never process a second batch entry."""

    tree = ast.parse(textwrap.dedent(inspect.getsource(modeling_minicpmo.MiniCPMO.get_audio_embedding_streaming)))
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    returns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Name)
        and node.value.id == "final_audio_embeds"
    ]
    assert returns
    for node in returns:
        ancestor = parents.get(node)
        while ancestor is not None and not isinstance(ancestor, (ast.For, ast.AsyncFor)):
            ancestor = parents.get(ancestor)
        assert ancestor is None, f"return at line {node.lineno} is inside a for loop"


def test_reset_classifier_keeps_attention_pooling_when_global_pool_is_map():
    model = VisionTransformer(
        img_size=32,
        patch_size=16,
        embed_dim=32,
        depth=1,
        num_heads=2,
        global_pool="map",
        num_classes=4,
    )
    assert model.attn_pool is not None

    model.reset_classifier(10, global_pool="map")
    assert model.attn_pool is not None

    model.reset_classifier(10, global_pool="avg")
    assert model.attn_pool is None


def test_codegen_tokenizer_model_input_names_are_per_instance():
    with_token_types = CodeGenTokenizer(return_token_type_ids=True)
    assert with_token_types.model_input_names == ["input_ids", "attention_mask", "token_type_ids"]

    without_token_types = CodeGenTokenizer(return_token_type_ids=False)
    assert without_token_types.model_input_names == ["input_ids", "attention_mask"]

    # A second instance must not append a duplicate to the shared class list.
    assert CodeGenTokenizer(return_token_type_ids=True).model_input_names == [
        "input_ids",
        "attention_mask",
        "token_type_ids",
    ]
    assert CodeGenTokenizer.model_input_names == ["input_ids", "attention_mask"]


def test_minicpmo26_set_input_embeddings_replaces_the_forward_table():
    """``MiniCPMO26`` assigned ``self.llm.token_embedding``, which registers a
    stray module on the decoder wrapper; the decoder kept its own table, so the
    replacement never reached the forward pass."""

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.token_embedding = nn.Embedding(8, 4)

        def get_input_embeddings(self):
            return self.model.token_embedding

        def set_input_embeddings(self, value):
            self.model.token_embedding = value

    decoder = Decoder()
    replacement = nn.Embedding(8, 4)

    modeling_minicpmo_26.MiniCPMO26.set_input_embeddings(
        types.SimpleNamespace(llm=decoder), replacement
    )

    assert decoder.model.token_embedding is replacement
    assert decoder.get_input_embeddings() is replacement
