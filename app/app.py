import streamlit as st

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


def main() -> None:
    st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")
    st.title("Iris Species Predictor for some v3")
    st.write(
        "Predicts the species of an iris flower (Setosa, Versicolor or Virginica) "
        "from four measurements in centimeters."
    )

    features = read_measurements()

    if st.button("Predict", type="primary"):
        species = predict(features)
        st.success(f"Predicted species: **{species.capitalize()}**")


if __name__ == "__main__":
    main()
