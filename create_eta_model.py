import pickle
import numpy as np
from sklearn.linear_model import LinearRegression

# Example training data
X = np.array([
    [1.0, 0.5, 1.0],
    [2.0, 1.0, 2.0],
    [3.0, 1.5, 3.0],
    [4.0, 2.0, 4.0],
    [5.0, 2.5, 5.0]
])

y = np.array([2.5, 5.0, 7.5, 10.0, 12.5])

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
model_path = r"D:\Users\Vidhya R\Desktop\AeroAI\models\eta_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"✅ ETA model saved successfully at: {model_path}")
