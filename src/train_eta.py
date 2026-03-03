import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# ---------------------------
# Step 0: Load preprocessed data
# ---------------------------
X_train = joblib.load(r'D:\Users\Vidhya R\Desktop\AeroAI\data\X_train.pkl')
X_test = joblib.load(r'D:\Users\Vidhya R\Desktop\AeroAI\data\X_test.pkl')
y_train = joblib.load(r'D:\Users\Vidhya R\Desktop\AeroAI\data\y_train.pkl')
y_test = joblib.load(r'D:\Users\Vidhya R\Desktop\AeroAI\data\y_test.pkl')

# ---------------------------
# Step 1: Train RandomForest (memory-friendly)
# ---------------------------
model = RandomForestRegressor(
    n_estimators=100,  # reduce if memory is tight
    max_depth=15,      # prevents trees from growing too large
    random_state=42,
    n_jobs=1           # single core reduces memory spikes
)

print("Training model...")
model.fit(X_train, y_train)

# ---------------------------
# Step 2: Predict and evaluate
# ---------------------------
y_pred = model.predict(X_test)

# RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# R²
r2 = r2_score(y_test, y_pred)

print(f"Training complete!")
print(f"RMSE on test set: {rmse:.2f}")
print(f"R² on test set: {r2:.4f}")

# ---------------------------
# Step 3: Save trained model
# ---------------------------
joblib.dump(model, r'D:\Users\Vidhya R\Desktop\AeroAI\models\eta_model.pkl')
print("Model saved at 'models/eta_model.pkl'")
