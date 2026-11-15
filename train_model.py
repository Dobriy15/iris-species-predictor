import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

iris = load_iris()
X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual vs predicted (first 10):")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(iris.target_names[actual], "->", iris.target_names[predicted])

accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
print("Correct predictions:", cm.trace())
print("Incorrect predictions:", cm.sum() - cm.trace())

joblib.dump(model, "model.joblib")
print("model.joblib created:", os.path.exists("model.joblib"))

loaded_model = joblib.load("model.joblib")
loaded_pred = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_pred)

print("Original model accuracy:", accuracy)
print("Loaded model accuracy:", loaded_accuracy)
print("Same predictions:", (y_pred == loaded_pred).all())
