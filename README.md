# Iris Species Predictor

[![Iris CI](https://github.com/Dobriy15/iris-species-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Dobriy15/iris-species-predictor/actions/workflows/ci.yml)

An Iris flower classifier (Logistic Regression, scikit-learn) with an interactive Streamlit web app, packaged as a Docker image and published to GitHub Container Registry by GitHub Actions.

Enter four flower measurements in centimeters, click **Predict**, and the app shows the predicted species: Setosa, Versicolor or Virginica.

## Project structure

```
iris-species-predictor/
├── .github/workflows/ci.yml
├── app/
│   ├── app.py
│   └── predict.py
├── tests/
│   └── test_app.py
├── Dockerfile
├── .dockerignore
├── model.joblib
├── train_model.py
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

| Path | Purpose |
|---|---|
| `app/predict.py` | Loads the trained model and returns the predicted species |
| `app/app.py` | Streamlit interface |
| `tests/test_app.py` | Tests for `predict()` |
| `train_model.py` | Trains, evaluates and saves the model to `model.joblib` |
| `.github/workflows/ci.yml` | Runs tests, builds the Docker image and publishes it to GHCR |
| `requirements.txt` | Pinned runtime dependencies |
| `requirements-dev.txt` | Runtime dependencies plus `pytest` |

## Model

- Dataset: Iris (150 samples, 4 features, 3 classes) from scikit-learn
- Features, in this order: sepal length, sepal width, petal length, petal width (cm)
- Algorithm: `LogisticRegression(max_iter=200)`
- Split: 80% training / 20% test, `random_state=42`

Retrain the model and recreate `model.joblib`:

```bash
python train_model.py
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

Open http://localhost:8501.

## Run with Docker

```bash
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```

Or pull the image published by CI:

```bash
docker pull ghcr.io/dobriy15/iris-streamlit:latest
docker run -p 8501:8501 ghcr.io/dobriy15/iris-streamlit:latest
```

Open http://localhost:8501.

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
2. **Build and publish Docker image** – runs only if the tests pass: builds the image and pushes it to `ghcr.io/dobriy15/iris-streamlit` with the tags `latest` and `sha-<commit>`.
