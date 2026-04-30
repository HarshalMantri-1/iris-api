from fastapi import FastAPI
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

app = FastAPI()

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# FIX: set random_state for consistent results
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/predict")
def predict(sl: float, sw: float, pl: float, pw: float):
    sample = [[sl, sw, pl, pw]]
    prediction = model.predict(sample)[0]
    class_name = iris.target_names[prediction]

    return {
        "prediction": int(prediction),
        "class_name": class_name
    }
