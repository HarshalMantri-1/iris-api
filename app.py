from fastapi import FastAPI
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Create FastAPI app
app = FastAPI()

# Load dataset and train model at startup
iris = load_iris()
X = iris.data
y = iris.target

model = DecisionTreeClassifier()
model.fit(X, y)

# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}

# Prediction endpoint
@app.get("/predict")
def predict(sl: float, sw: float, pl: float, pw: float):
    sample = [[sl, sw, pl, pw]]
    prediction = model.predict(sample)[0]
    class_name = iris.target_names[prediction]

    return {
        "prediction": int(prediction),
        "class_name": class_name
    }