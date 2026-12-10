# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the package-owned runtime with the previous dependencies blocked."""

import base64
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def _run_without_external_packages(code, *paths):
    preamble = """
        import sys

        forbidden = {"defuser", "sentencepiece", "tiktoken", "tokenicer", "tokenicer_serialized", "transformers"}
        assert forbidden.isdisjoint(name.partition(".")[0] for name in sys.modules)

        class BlockExternalPackages:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in forbidden:
                    raise AssertionError(f"Unexpected external import {fullname}")

        sys.meta_path.insert(0, BlockExternalPackages())
    """
    subprocess.run(
        [sys.executable, "-c", dedent(preamble) + dedent(code), *map(str, paths)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_owned_tokenizer_reads_binary_models_and_byte_ranks(tmp_path):
    sentencepiece = Path(__file__).parent / "fixtures" / "tokenizer_engines" / "interns1.model"
    ranks = tmp_path / "tiny.tiktoken"
    tokens = [bytes([value]) for value in range(256)] + [b"he"]
    ranks.write_bytes(b"".join(base64.b64encode(token) + b" %d\n" % index for index, token in enumerate(tokens)))

    _run_without_external_packages(
        r"""
        from gptqmodel_torch import load_tokenizer

        piece = load_tokenizer(sys.argv[1], asset_format="sentencepiece", add_bos=True, add_eos=True)
        assert piece.encode("CCO") == [1, 7, 7, 14, 2]
        assert piece.decode([1, 7, 23, 2]) == "CN"

        bpe = load_tokenizer(
            sys.argv[2], asset_format="tiktoken", pattern=r"\S+|\s+", special_tokens={"<eos>": 257},
        )
        assert bpe.encode("hello<eos>", allowed_special={"<eos>"}) == [256, 108, 108, 111, 257]
        assert bpe.decode([256, 108, 108, 111, 257]) == "hello<eos>"
        assert bpe.decode(bpe.encode("hello 世界")) == "hello 世界"
        """,
        sentencepiece,
        ranks,
    )


def test_owned_bpe_preserves_wide_python_integer_ranks():
    _run_without_external_packages(
        """
        from gptqmodel_torch.tokenization import EngineConfig
        from gptqmodel_torch.tokenization.engines._jit import kernels

        singles = {b"a": 0, b"b": 1, b"c": 2}
        wide = 1 << 80
        for jit in (False, True):
            merge = kernels(EngineConfig(jit=jit)).byte_pair_encode
            assert merge(b"abc", singles | {b"ab": wide}) == [0, 1, 2]
            assert merge(b"abc", singles | {b"ab": -wide}) == [-wide, 2]
        """,
    )


def test_owned_defusion_splits_a_biased_projection_without_transformers():
    _run_without_external_packages(
        """
        import torch
        from torch import nn
        from torch.nn import functional as F

        from gptqmodel_torch.defusing.modeling.runtime_defusion import patch_split_gate_up_mlp

        torch.manual_seed(183)
        block = nn.Module()
        block.gate_up_proj = nn.Linear(4, 8).double()
        block.down_proj = nn.Linear(4, 4).double()
        block.activation_fn = F.silu
        inputs = torch.randn(3, 4, dtype=torch.float64)
        with torch.inference_mode():
            fused = block.gate_up_proj
            gate, up = fused(inputs).chunk(2, dim=-1)
            expected = block.down_proj(F.silu(gate) * up)

            assert patch_split_gate_up_mlp(block)
            assert not patch_split_gate_up_mlp(block)
            assert not hasattr(block, "gate_up_proj")
            for name, weight, bias in zip(("gate_proj", "up_proj"), fused.weight.chunk(2), fused.bias.chunk(2)):
                projection = getattr(block, name)
                torch.testing.assert_close(projection.weight, weight, rtol=0, atol=0)
                torch.testing.assert_close(projection.bias, bias, rtol=0, atol=0)
            torch.testing.assert_close(block(inputs), expected, rtol=1e-14, atol=1e-14)
        """,
    )
