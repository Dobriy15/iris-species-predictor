from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.base import ClassifierMixin
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
FEATURE_COUNT = 4
SPECIES = tuple(str(name) for name in load_iris().target_names)


@lru_cache(maxsize=1)
def load_model() -> ClassifierMixin:
    return joblib.load(MODEL_PATH)


def predict(features: Sequence[float]) -> str:
    if len(features) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} features, got {len(features)}")
    sample = [[float(value) for value in features]]
    label = int(load_model().predict(sample)[0])
    return SPECIES[label]
