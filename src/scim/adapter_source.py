"""Resolve whether a local model path is a full checkpoint or a PEFT adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSource:
    """The base checkpoint and optional adapter represented by a model argument."""

    requested_path: str
    base_model_path: str
    adapter_path: str | None

    @property
    def is_adapter(self) -> bool:
        return self.adapter_path is not None


def resolve_model_source(model_path: str) -> ModelSource:
    """Read a local PEFT adapter's base checkpoint without loading model weights."""
    adapter_config_path = Path(model_path) / "adapter_config.json"
    if not adapter_config_path.is_file():
        return ModelSource(
            requested_path=model_path,
            base_model_path=model_path,
            adapter_path=None,
        )

    try:
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid PEFT adapter config: {adapter_config_path}") from error

    base_model_path = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model_path, str) or not base_model_path.strip():
        raise ValueError(
            f"PEFT adapter config has no usable base_model_name_or_path: {adapter_config_path}"
        )

    return ModelSource(
        requested_path=model_path,
        base_model_path=base_model_path,
        adapter_path=model_path,
    )
