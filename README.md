# Iris Species Predictor

[![Iris CI](https://github.com/Dobriy15/iris-species-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Dobriy15/iris-species-predictor/actions/workflows/ci.yml)

An Iris flower classifier with an interactive Streamlit web app. Four models are compared and tracked with MLflow, the best one is registered in the MLflow Model Registry, and the app is packaged as a Docker image and published to GitHub Container Registry by GitHub Actions.

Enter four flower measurements in centimeters, click **Predict**, and the app shows the predicted species: Setosa, Versicolor or Virginica. The footer shows which model is in use and links to the MLflow run that produced it.

## Project structure

```
iris-species-predictor/
├── .github/workflows/ci.yml
├── app/
│   ├── app.py
│   ├── predict.py
│   ├── metadata.py
│   ├── model.joblib
│   └── model_meta.json
├── tests/
│   └── test_app.py
├── train_model.py
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── requirements-train.txt
```

| Path | Purpose |
|---|---|
| `train_model.py` | Trains four models, tracks them in MLflow, selects and registers the best one |
| `app/model.joblib` | The selected model used by the app |
| `app/model_meta.json` | Name, metrics, MLflow run ID and versions of the selected model |
| `app/predict.py` | Loads the model and returns the predicted species |
| `app/metadata.py` | Reads `model_meta.json` |
| `app/app.py` | Streamlit interface |
| `tests/test_app.py` | Tests for predictions and model metadata |
| `.github/workflows/ci.yml` | Runs tests, builds the Docker image and publishes it to GHCR |
| `requirements.txt` | Pinned app dependencies (used in the Docker image) |
| `requirements-dev.txt` | App dependencies plus `pytest` |
| `requirements-train.txt` | App dependencies plus MLflow and matplotlib for training |

## Training and experiment tracking

The Iris dataset (150 samples) is split once, stratified, with `random_state=42`:

| Split | Samples | Used for |
|---|---|---|
| Train | 90 | Fitting the models |
| Validation | 30 | Comparing the models and selecting the best one |
| Test | 30 | Final check of the selected model only |

Candidates (Logistic Regression, SVM and KNN use a `StandardScaler` in a scikit-learn `Pipeline`):

| Model | Parameters |
|---|---|
| Random Forest | `n_estimators=200`, `max_depth=None` |
| Logistic Regression | `C=1.0`, `max_iter=1000` |
| SVM | `C=1.0`, `kernel="rbf"`, `gamma="scale"`, probabilities from `CalibratedClassifierCV` (sigmoid) |
| KNN | `n_neighbors=5`, `weights="uniform"` |

Each model gets its own run in the `iris-model-zoo` MLflow experiment with its parameters, the tag `version=v1.0.0`, the validation metrics (accuracy, F1-macro, precision-macro, recall-macro, one-vs-rest ROC-AUC) and the artifacts: confusion matrix, classification report, `model.joblib` and an MLflow model.

The model with the highest validation F1-macro wins. A tie is resolved by ROC-AUC, then by the order of the candidates. The winner is evaluated on the test split, saved to `app/model.joblib` and `app/model_meta.json`, and registered as a new version of `IrisModel`.

### Run training

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
```

Terminal 1, from the project root (keep it running):

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Terminal 2:

```bash
python train_model.py
```

Open http://localhost:5000 to explore the experiment, the runs and the registered model.

On macOS, port 5000 may be taken by AirPlay Receiver. Turn it off in System Settings → General → AirDrop & Handoff.

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Open http://localhost:8501.

## Run with Docker

```bash
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```

Or pull the image published by CI (built for `linux/amd64` and `linux/arm64`):

```bash
docker pull ghcr.io/dobriy15/iris-streamlit:latest
docker run -p 8501:8501 ghcr.io/dobriy15/iris-streamlit:latest
```

## Example inputs

| Sepal length | Sepal width | Petal length | Petal width | Prediction |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Continuous integration

Every push runs the [Iris CI](.github/workflows/ci.yml) workflow:

1. **Run tests** – installs the dependencies and runs `pytest`.
2. **Build and publish Docker image** – runs only if the tests pass: builds the image for `linux/amd64` and `linux/arm64` and pushes it to `ghcr.io/dobriy15/iris-streamlit` with the tags `latest` and `sha-<commit>`.
