from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(
    title="PlaceMux FP Reduction API",
    version="1.0"
)

model = joblib.load("models/fp_reduction_model.pkl")


@app.get("/")
def home():
    return {
        "message": "Welcome to PlaceMux FP Reduction API"
    }


@app.post("/predict")
def predict():

    candidate = pd.DataFrame({
        "Eye_Movement": [12],
        "Tab_Switches": [7],
        "Multiple_Faces": [1],
        "Face_Missing": [0],
        "Audio_Noise": [65],
        "Suspicious_Activity": [72]
    })

    prediction = model.predict(candidate)

    if prediction[0] == 1:
        result = "Cheating Detected"
    else:
        result = "Genuine Candidate"

    return {
        "Prediction": result
    }