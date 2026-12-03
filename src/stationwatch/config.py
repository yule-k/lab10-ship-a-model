"""Settings that live outside the code.

Precedence, from weakest to strongest:
    defaults in this file < a YAML file < STATIONWATCH_* environment variables
    < overrides (values from the command line)
"""

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODELS = ("logreg", "forest")


@dataclass(frozen=True)
class Config:
    seed: int = 7
    model: str = "logreg"
    C: float = 1.0  # logistic regression: inverse regularization strength
    n_estimators: int = 100  # random forest: number of trees
    max_iter: int = 2000
    threshold: float = 0.5  # warn when the chance of running empty is this or more
    min_precision: float = 0.5  # guardrail when choosing a model
    registry_dir: str = "registry"
    tracking_dir: str = "runs"

    def __post_init__(self):
        # Runs as soon as a Config is built, so a bad setting stops everything.
        self.validate()

    def validate(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.C <= 0:
            raise ValueError(f"C must be positive, got {self.C}")
        if self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be at least 1, got {self.n_estimators}"
            )
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1, got {self.threshold}")
        if not 0 <= self.min_precision <= 1:
            raise ValueError(
                f"min_precision must be between 0 and 1, got {self.min_precision}"
            )
        return self

    def as_dict(self):
        return asdict(self)


def _convert(name, value):
    """Turn a string from the environment into the type the field expects."""
    kind = {f.name: f.type for f in fields(Config)}[name]
    return kind(value)


def load_config(path=None, overrides=None, environ=None):
    """Build a checked Config from a YAML file, the environment and overrides."""
    values = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        values.update(loaded)
    environ = os.environ if environ is None else environ
    names = {f.name for f in fields(Config)}
    for name in names:
        key = ENV_PREFIX + name.upper()
        if key in environ:
            values[name] = _convert(name, environ[key])
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"unknown setting(s): {sorted(unknown)}")
    return Config(**values)
