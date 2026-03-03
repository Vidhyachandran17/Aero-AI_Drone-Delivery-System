import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# Generate dummy training data
# -----------------------------
# 3 features: distance_km, payload_kg, wind_speed
X = np.random.rand(500, 3) * np.array([20, 5, 30])  # distances 0-20km, payload 0-5kg, wind 0-30 km/h

# Target: ETA in minutes (randomly generated for demo)
y = X[:, 0] * 2 + X[:, 1] * 5 + X[:, 2] * 0.5 + np.random.randn(500)  # some function

# -----------------------------
# Train RandomForestRegressor
# -----------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# -----------------------------
# Save the model
# -----------------------------
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
joblib.dump(model, os.path.join(MODEL_DIR, "eta_model.pkl"))

print("Dummy ETA model created and saved as eta_model.pkl")
