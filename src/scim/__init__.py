"""SCIM: Spoken-Context Interpretation of Movements."""

from .adapter_source import ModelSource, resolve_model_source
from .config import SCIMConfig

__all__ = [
    "ModelSource",
    "SCIMConfig",
    "resolve_model_source",
]
