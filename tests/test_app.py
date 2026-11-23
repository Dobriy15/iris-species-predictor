"""Tests for the prediction function in app/predict.py.

Run from the project root:
    python -m pytest
"""

import sys
from pathlib import Path

import pytest

# Make app/ importable no matter which directory pytest is started from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from predict import predict  # noqa: E402

# predict() returns a species name (see app/predict.py), not a numeric class ID.
VALID_SPECIES = {"setosa", "versicolor", "virginica"}


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert isinstance(result, str)
    assert result in VALID_SPECIES


@pytest.mark.parametrize(
    "features, expected",
    [
        ([5.1, 3.5, 1.4, 0.2], "setosa"),
        ([7.0, 3.2, 4.7, 1.4], "versicolor"),
        ([6.3, 3.3, 6.0, 2.5], "virginica"),
    ],
)
def test_prediction_for_typical_flowers(features, expected):
    assert predict(features) == expected


def test_wrong_number_of_features_raises_error():
    with pytest.raises(ValueError):
        predict([5.1, 3.5, 1.4])
