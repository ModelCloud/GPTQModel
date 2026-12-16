# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Hub upload helpers for configuration objects.

Adapted from ``transformers.utils.hub`` (Apache-2.0, Copyright 2022 The
HuggingFace Team) so the package-owned configuration base does not import the
framework for ``PushToHubMixin`` or ``hf_api``.
"""

from __future__ import annotations

import functools
import os
import tempfile
import types
from typing import cast

from huggingface_hub import CommitOperationAdd, HfApi, ModelCard, ModelCardData
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

from ....version import __version__
from .logging import get_logger


logger = get_logger(__name__)

_hf_api: HfApi | None = None


def hf_api() -> HfApi:
    """Return the shared package-tagged Hub client."""
    global _hf_api
    if _hf_api is None:
        _hf_api = HfApi(library_name="gptqmodel", library_version=__version__)
    return _hf_api


def copy_func(f):
    """Return a shallow copy of ``f`` with its metadata and defaults."""
    g = types.FunctionType(
        f.__code__,
        f.__globals__,
        name=f.__name__,
        argdefs=f.__defaults__,
        closure=f.__closure__,
    )
    g = cast(types.FunctionType, functools.update_wrapper(g, f))
    g.__kwdefaults__ = f.__kwdefaults__
    return g


def create_and_tag_model_card(repo_id: str, tags: list[str] | None = None, token: str | None = None) -> ModelCard:
    try:
        model_card = ModelCard.load(repo_id, token=token)
    except EntryNotFoundError:
        description = (
            "This is the model card of a GPT-QModel model that has been pushed on the Hub. "
            "This model card has been automatically generated."
        )
        card_data = ModelCardData(tags=[] if tags is None else tags, library_name="gptqmodel")
        model_card = ModelCard.from_template(card_data, model_description=description)

    if tags is not None:
        if model_card.data.tags is None:
            model_card.data.tags = []
        for model_tag in tags:
            if model_tag not in model_card.data.tags:
                model_card.data.tags.append(model_tag)

    return model_card


class PushToHubMixin:
    """Upload a saved object's directory to the Hugging Face Hub."""

    def _get_files_timestamps(self, working_dir: str | os.PathLike):
        return {f: os.path.getmtime(os.path.join(working_dir, f)) for f in os.listdir(working_dir)}

    def _upload_modified_files(
        self,
        working_dir: str | os.PathLike,
        repo_id: str,
        files_timestamps: dict[str, float],
        commit_message: str | None = None,
        token: bool | str | None = None,
        create_pr: bool = False,
        revision: str | None = None,
        commit_description: str | None = None,
    ):
        if commit_message is None:
            if "Model" in self.__class__.__name__:
                commit_message = "Upload model"
            elif "Config" in self.__class__.__name__:
                commit_message = "Upload config"
            elif "Tokenizer" in self.__class__.__name__:
                commit_message = "Upload tokenizer"
            elif "FeatureExtractor" in self.__class__.__name__:
                commit_message = "Upload feature extractor"
            elif "Processor" in self.__class__.__name__:
                commit_message = "Upload processor"
            else:
                commit_message = f"Upload {self.__class__.__name__}"

        modified_files = [
            f
            for f in os.listdir(working_dir)
            if f not in files_timestamps or os.path.getmtime(os.path.join(working_dir, f)) > files_timestamps[f]
        ]
        modified_files = [
            f
            for f in modified_files
            if os.path.isfile(os.path.join(working_dir, f)) or os.path.isdir(os.path.join(working_dir, f))
        ]

        operations = []
        for file in modified_files:
            if os.path.isdir(os.path.join(working_dir, file)):
                for f in os.listdir(os.path.join(working_dir, file)):
                    operations.append(
                        CommitOperationAdd(
                            path_or_fileobj=os.path.join(working_dir, file, f),
                            path_in_repo=os.path.join(file, f),
                        )
                    )
            else:
                operations.append(
                    CommitOperationAdd(path_or_fileobj=os.path.join(working_dir, file), path_in_repo=file)
                )

        if revision is not None and not revision.startswith("refs/pr"):
            try:
                hf_api().create_branch(repo_id=repo_id, branch=revision, token=token, exist_ok=True)
            except HfHubHTTPError as error:
                if error.response.status_code == 403 and create_pr:
                    pass
                else:
                    raise

        logger.info(f"Uploading the following files to {repo_id}: {','.join(modified_files)}")
        return hf_api().create_commit(
            repo_id=repo_id,
            operations=operations,
            commit_message=commit_message,
            commit_description=commit_description,
            token=token,
            create_pr=create_pr,
            revision=revision,
        )

    def save_pretrained(self, *args, **kwargs):
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement `save_pretrained` to use `push_to_hub`."
        )

    def push_to_hub(
        self,
        repo_id: str,
        *,
        commit_message: str | None = None,
        commit_description: str | None = None,
        private: bool | None = None,
        token: bool | str | None = None,
        revision: str | None = None,
        create_pr: bool = False,
        max_shard_size: int | str | None = "50GB",
        tags: list[str] | None = None,
    ) -> str:
        repo_id = hf_api().create_repo(repo_id, private=private, token=token, exist_ok=True).repo_id
        model_card = create_and_tag_model_card(repo_id, tags, token=token)

        with tempfile.TemporaryDirectory() as tmp_dir:
            self.save_pretrained(tmp_dir, max_shard_size=max_shard_size)
            model_card.save(os.path.join(tmp_dir, "README.md"))
            return self._upload_modified_files(
                tmp_dir,
                repo_id,
                files_timestamps={},
                commit_message=commit_message,
                token=token,
                create_pr=create_pr,
                revision=revision,
                commit_description=commit_description,
            )


__all__ = ["PushToHubMixin", "copy_func", "create_and_tag_model_card", "hf_api"]
