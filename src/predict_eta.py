import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from scipy.sparse import hstack

# ---------------------------
# Step 1: Load trained model and encoder
# ---------------------------
try:
    model = joblib.load('models/eta_model.pkl')
    encoder = joblib.load('models/encoder.pkl')
    print("Model and encoder loaded successfully!")
except Exception as e:
    print(f"Error loading model or encoder: {e}")
    exit(1)

# ---------------------------
# Step 2: Load new/test data
# ---------------------------
sample_path = 'data/drone_delivery_sample.csv'
full_path = 'data/drone_delivery.csv'

try:
    df_new = pd.read_csv(sample_path)
    print(f"Loaded sample data: {sample_path}")
except FileNotFoundError:
    try:
        df_new = pd.read_csv(full_path)
        print(f"Sample not found. Loaded full dataset: {full_path}")
    except FileNotFoundError:
        print(f"Error: Neither {sample_path} nor {full_path} exist.")
        exit(1)

# ---------------------------
# Step 3: Handle missing values
# ---------------------------
num_cols = ['drone_speed_kmph', 'payload_weight_kg', 'distance_km',
            'battery_efficiency', 'wind_speed_kmph', 'temperature_c',
            'humidity_percent']
cat_cols = ['drone_id', 'drone_type', 'climate_condition',
            'source_area', 'destination_area', 'traffic_condition']

num_imputer = SimpleImputer(strategy='median')
df_new[num_cols] = num_imputer.fit_transform(df_new[num_cols])

cat_imputer = SimpleImputer(strategy='constant', fill_value='Unknown')
df_new[cat_cols] = cat_imputer.fit_transform(df_new[cat_cols])

# ---------------------------
# Step 4: Handle outliers (same rules as preprocessing)
# ---------------------------
df_new['drone_speed_kmph'] = df_new['drone_speed_kmph'].clip(lower=0)
df_new['payload_weight_kg'] = df_new['payload_weight_kg'].clip(lower=0)
df_new['distance_km'] = df_new['distance_km'].clip(lower=0)
df_new['battery_efficiency'] = df_new['battery_efficiency'].clip(lower=0, upper=100)

# ---------------------------
# Step 5: Encode categorical columns
# ---------------------------
X_cat_sparse = encoder.transform(df_new[cat_cols])

# ---------------------------
# Step 6: Combine numeric and categorical
# ---------------------------
X_numeric = df_new.drop(columns=cat_cols + ['ETA_actual_min'], errors='ignore').apply(pd.to_numeric, errors='coerce').fillna(0)
X_numeric_values = X_numeric.values.astype(np.float32)

X_sparse = hstack([X_numeric_values, X_cat_sparse])

# ---------------------------
# Step 7: Predict ETA
# ---------------------------
y_pred = model.predict(X_sparse)

# ---------------------------
# Step 8: Show predictions
# ---------------------------
df_new['ETA_predicted_min'] = y_pred
print(df_new[['order_id', 'ETA_predicted_min']].head())

# Optional: Save predictions
df_new.to_csv('data/drone_delivery_predictions.csv', index=False)
print("Predictions saved to 'data/drone_delivery_predictions.csv'")
