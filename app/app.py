import streamlit as st

from metadata import MLFLOW_UI_URL, load_metadata
from predict import predict

MEASUREMENTS = {
    "Sepal length (cm)": 5.1,
    "Sepal width (cm)": 3.5,
    "Petal length (cm)": 1.4,
    "Petal width (cm)": 0.2,
}


def read_measurements() -> list[float]:
    return [
        st.number_input(label, min_value=0.0, max_value=10.0, value=default, step=0.1, format="%.1f")
        for label, default in MEASUREMENTS.items()
    ]


def show_model_info() -> None:
    metadata = load_metadata()
    if metadata is None:
        return

    registered = metadata["registered_model"]
    st.divider()
    st.caption(
        f"Version: **{metadata['version']}** · "
        f"Best model: **{metadata['best_model']}** · "
        f"Accuracy: **{metadata['metrics']['accuracy']:.3f}** "
        f"({metadata['evaluation_split']}) · "
        f"Registry: **{registered['name']} v{registered['version']}**"
    )
    st.caption(f"MLflow run: `{metadata['mlflow_run_id']}` · [Open MLflow UI]({MLFLOW_UI_URL})")


def main() -> None:
    st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")
    st.title("Iris Species Predictor")
    st.write(
        "Predicts the species of an iris flower (Setosa, Versicolor or Virginica) "
        "from four measurements in centimeters."
    )

    features = read_measurements()

    if st.button("Predict", type="primary"):
        species = predict(features)
        st.success(f"Predicted species: **{species.capitalize()}**")

    show_model_info()


if __name__ == "__main__":
    main()
