# Adapted for GPT-QModel from Tokenicer 0.0.30.
# SPDX-License-Identifier: Apache-2.0
"""Build in a temporary directory in a separate interpreter."""

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup


if __name__ == "__main__":
    source = Path(__file__).with_name("_kernels.py")
    setup(
        name="gptqmodel-tokenizer-jit",
        packages=[],
        ext_modules=cythonize(
            [Extension("_gptqmodel_tokenizer_native", [str(source)])],
            build_dir="generated",
            compiler_directives={
                "language_level": 3,
                "annotation_typing": False,
                "freethreading_compatible": True,
            },
        ),
        script_args=["build_ext", "--build-lib", "."],
    )
