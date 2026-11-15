import streamlit as st

from predict import predict

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")

st.title("Iris Species Predictor")
st.write(
    "This app predicts the **species of an iris flower** (Setosa, Versicolor "
    "or Virginica) from four measurements, using the logistic regression "
    "model trained in Delivery 1."
)
st.write("Enter the four measurements **in centimeters**, then click **Predict**.")

sepal_length = st.number_input(
    "Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1, format="%.1f"
)
sepal_width = st.number_input(
    "Sepal width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1, format="%.1f"
)
petal_length = st.number_input(
    "Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1, format="%.1f"
)
petal_width = st.number_input(
    "Petal width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1, format="%.1f"
)

if st.button("Predict", type="primary"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: **{species.capitalize()}**")
    st.caption(f"Values sent to the model: {[features]}")
