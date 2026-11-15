"""Quick checks for app/predict.py.  Run from the project root:  python -m pytest"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from predict import predict  # noqa: E402


def test_setosa():
    assert predict([5.1, 3.5, 1.4, 0.2]) == "setosa"


def test_versicolor():
    assert predict([7.0, 3.2, 4.7, 1.4]) == "versicolor"


def test_virginica():
    assert predict([6.3, 3.3, 6.0, 2.5]) == "virginica"


def test_wrong_number_of_features():
    with pytest.raises(ValueError):
        predict([5.1, 3.5, 1.4])
