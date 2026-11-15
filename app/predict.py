"""Prediction logic for the Iris Species Predictor.

Loads the classifier trained in Delivery 1 (model.joblib in the project root)
and turns four flower measurements into a species name.
"""

from pathlib import Path

import joblib
from sklearn.datasets import load_iris

# model.joblib lives one level above this file (project root), both locally
# and inside the Docker image (/app/model.joblib next to /app/app/predict.py).
# Resolving it from __file__ makes the path independent of the working directory.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"

# Order used during training (load_iris().feature_names).
FEATURE_NAMES = ("sepal length", "sepal width", "petal length", "petal width")

# Numeric label -> species name: 0 = setosa, 1 = versicolor, 2 = virginica.
SPECIES_NAMES = [str(name) for name in load_iris().target_names]

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. Run `python train_model.py` "
        "from the project root to create it."
    )

model = joblib.load(MODEL_PATH)


def predict(features):
    """Return the predicted Iris species for one flower.

    features: four numbers in centimeters, in the order
    sepal length, sepal width, petal length, petal width.
    """
    if len(features) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features in the order {FEATURE_NAMES}, "
            f"got {len(features)}."
        )

    # One flower -> a collection containing one sample: [[f1, f2, f3, f4]]
    sample = [[float(value) for value in features]]
    label = int(model.predict(sample)[0])
    return SPECIES_NAMES[label]
