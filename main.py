from src.preprocess import load_data, preprocess_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("=" * 60)
print("PLACEMUX - FP REDUCTION SYSTEM")
print("=" * 60)

# Load Dataset
df = load_data()

# Preprocess
X, y = preprocess_data(df)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy : {accuracy:.2f}")

# Save Model
joblib.dump(model, "models/fp_reduction_model.pkl")

print("\nModel Saved Successfully!")
print("\nProject Executed Successfully!")