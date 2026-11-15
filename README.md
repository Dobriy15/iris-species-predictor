# Iris Species Predictor

An Iris flower classifier (Logistic Regression, scikit-learn) with an interactive Streamlit web app, packaged as a Docker image.

| Delivery | What was done | Files |
|---|---|---|
| 1 | Train and evaluate the model, save it to `model.joblib` | `train_model.py`, `model.joblib` |
| 2 | Interactive Streamlit prediction app | `app/predict.py`, `app/app.py` |
| 3 | Containerize the app with Docker | `Dockerfile`, `.dockerignore`, `requirements.txt` |

## Project structure

```
iris-species-predictor/
├── Dockerfile            # image build instructions
├── .dockerignore         # files excluded from the build context
├── .gitignore
├── requirements.txt      # pinned package versions (==)
├── model.joblib          # trained model (Delivery 1)
├── train_model.py        # model training script (Delivery 1)
├── app/
│   ├── predict.py        # loads the model, defines predict(features)
│   └── app.py            # Streamlit interface
└── tests/
    └── test_predict.py   # tests for predict()
```

## Run locally (Deliveries 1–2)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py              # optional: retrain and recreate model.joblib
streamlit run app/app.py           # http://localhost:8501
```

## Run with Docker (Delivery 3)

From the project root (the folder that contains the `Dockerfile`):

```bash
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```

Open http://localhost:8501, enter the four measurements and click **Predict**.

Example inputs:

| Sepal length | Sepal width | Petal length | Petal width | Prediction |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

Stop the container with `Ctrl+C`, or `docker ps` followed by `docker stop <container-id>`.

## Tests

```bash
pip install pytest
python -m pytest
```

## Key concepts

**Image vs. container.** An image is the immutable result of `docker build`: Python, the installed packages, the code and the model. A container is a running instance of an image created by `docker run`. Several containers can be started from one image, and stopping a container does not delete the image.

**The final `.` in `docker build -t iris-streamlit .`** is the build context, the current directory. `COPY` can only use files from it (minus whatever `.dockerignore` excludes), so the command must be run from the project root. `-t iris-streamlit` names the image.

**Why `model.joblib` must be inside the image.** The app does not retrain the model; it only loads the saved one. A container cannot see files on the host, so without the model in the image `predict.py` would fail to load it. In the image the model is at `/app/model.joblib`, and `predict.py` resolves it one level above its own folder (`/app/app/../model.joblib`), so the paths match.

**What `-p 8501:8501` does.** It publishes a port as `HOST_PORT:CONTAINER_PORT`: requests to port 8501 on the host are forwarded to port 8501 inside the container, where Streamlit listens. `EXPOSE` in the Dockerfile only documents the port; it does not publish it.

**Why `--server.address=0.0.0.0`.** Streamlit has to listen on all of the container's network interfaces, not only on its internal localhost; otherwise the browser on the host cannot connect.

**Why versions are pinned.** `model.joblib` was saved with scikit-learn 1.9.1, and loading it with a different version may produce warnings or errors. Exact versions make the build reproducible.

**Feature order and double brackets.** The model identifies features only by position: `[sepal length, sepal width, petal length, petal width]`. `predict()` expects a collection of samples, so a single flower is passed as `[[5.1, 3.5, 1.4, 0.2]]` (outer list = collection, inner list = the four measurements).
