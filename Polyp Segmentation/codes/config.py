"""Validated experiment configuration, independent of TensorFlow imports."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:

    dataset_dir: str = "data/Kvasir-SEG"
    output_dir: str = "runs/paper"
    seed: int = 42
    split_fraction: float = 0.1
    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 1e-6
    momentum: float = 0.9
    backbone_weights: str | None = "imagenet"
    steps_per_epoch: int | None = None
    early_stopping_patience: int = 10
    lr_patience: int = 2
    lr_factor: float = 0.5
    cache_dataset: bool = True
    augment_training: bool = True
    augment_validation: bool = True
    threshold: float = 0.5

    def __post_init__(self):
        for name in ("batch_size", "epochs"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.steps_per_epoch is not None and (
            type(self.steps_per_epoch) is not int or self.steps_per_epoch <= 0
        ):
            raise ValueError("steps_per_epoch must be null or a positive integer.")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        if self.backbone_weights not in (None, "imagenet"):
            raise ValueError("backbone_weights must be null or imagenet.")
        for name in ("seed", "early_stopping_patience", "lr_patience"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if not 0 < self.split_fraction < 0.5:
            raise ValueError("split_fraction must be between 0 and 0.5.")
        if not 0 < self.learning_rate < 1:
            raise ValueError("learning_rate must be between 0 and 1.")
        if not 0 < self.lr_factor < 1:
            raise ValueError("lr_factor must be between 0 and 1.")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1.")
        for name in ("cache_dataset", "augment_training", "augment_validation"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false.")
        for name in ("dataset_dir", "output_dir"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty path string.")

    @classmethod
    def load(cls, path):
        """Read JSON; relative paths are resolved from the working directory."""
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object.")
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        return cls(**values)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
