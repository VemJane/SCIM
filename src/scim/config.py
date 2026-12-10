"""Configuration dataclass for SCIM (Section 4.1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal


RoutingMode = Literal[
    "uniform",
    "shared",
    "indep_softmax",
    "indep_sparsemax",
    "diff_sparsemax",
]


@dataclass
class SCIMConfig:
    """Architectural and optimisation hyperparameters matching the IJCV paper.

    Defaults match Section 4.1:
      - d_model (d_e) = 128
      - audio_dim = 8 (4 eGeMAPS prosody descriptors x {mean, std})
      - visual_dim = 12 (6 facial/head kinematic channels x {mean, std})
      - num_prior_tokens (k) = 16
      - qwen_hidden = 2048 (Qwen2.5-3B-Instruct hidden width)
      - kappa_init = 1.0, tau_init = 1.0
      - ccal_margin (eta) = 0.25, lambda_spec = 0.1, lambda_cross = 0.1
    """

    d_model: int = 128
    audio_dim: int = 8
    visual_dim: int = 12
    qwen_hidden: int = 2048
    num_prior_tokens: int = 16
    use_modulation: bool = True
    routing_mode: RoutingMode = "diff_sparsemax"
    kappa_init: float = 1.0
    tau_init: float = 1.0
    eps: float = 1e-6
    ccal_margin: float = 0.25
    lambda_spec: float = 0.1
    lambda_cross: float = 0.1
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "SCIMConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
