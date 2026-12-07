import hashlib

import pytest

from metadata import load_metadata
from predict import MODEL_PATH, predict

VALID_SPECIES = {"setosa", "versicolor", "virginica"}
REQUIRED_METADATA = {"best_model", "metrics", "mlflow_run_id", "version"}


def test_prediction_returns_valid_class():
    result = predict([5.1, 3.5, 1.4, 0.2])
    assert result in VALID_SPECIES


@pytest.mark.parametrize(
    ("features", "expected"),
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


def test_metadata_has_required_fields():
    metadata = load_metadata()
    assert metadata is not None
    assert REQUIRED_METADATA <= metadata.keys()
    assert {"accuracy", "f1_macro"} <= metadata["metrics"].keys()


def test_model_file_matches_metadata():
    metadata = load_metadata()
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == metadata["model_sha256"]
