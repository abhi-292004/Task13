import pandas as pd
import joblib

# Load Saved Model
model = joblib.load("models/fp_reduction_model.pkl")

# New Candidate Data
new_candidate = pd.DataFrame({
    "Eye_Movement": [12],
    "Tab_Switches": [7],
    "Multiple_Faces": [1],
    "Face_Missing": [0],
    "Audio_Noise": [65],
    "Suspicious_Activity": [72]
})

# Prediction
prediction = model.predict(new_candidate)

print("=" * 50)

if prediction[0] == 1:
    print("Prediction : Cheating Detected")
else:
    print("Prediction : Genuine Candidate")

print("=" * 50)