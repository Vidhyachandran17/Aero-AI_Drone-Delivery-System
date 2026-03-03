import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from scipy.sparse import hstack
import joblib

# ---------------------------
# Step 0: Load dataset
# ---------------------------
df = pd.read_csv(r'D:\Users\Vidhya R\Desktop\AeroAI\data\drone_delivery.csv')

# ---------------------------
# Step 1: Handle missing values
# ---------------------------
num_cols = ['drone_speed_kmph', 'payload_weight_kg', 'distance_km',
            'battery_efficiency', 'wind_speed_kmph', 'temperature_c',
            'humidity_percent', 'ETA_actual_min']
num_imputer = SimpleImputer(strategy='median')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

cat_cols = ['drone_id', 'drone_type', 'climate_condition',
            'source_area', 'destination_area', 'traffic_condition']
cat_imputer = SimpleImputer(strategy='constant', fill_value='Unknown')
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# ---------------------------
# Step 2: Handle outliers
# ---------------------------
df['drone_speed_kmph'] = df['drone_speed_kmph'].clip(lower=0)
df['payload_weight_kg'] = df['payload_weight_kg'].clip(lower=0)
df['distance_km'] = df['distance_km'].clip(lower=0)
df['battery_efficiency'] = df['battery_efficiency'].clip(lower=0, upper=100)
df['ETA_actual_min'] = df['ETA_actual_min'].clip(lower=0)

# ---------------------------
# Step 3: Sparse one-hot encode categorical columns
# ---------------------------
encoder = OneHotEncoder(sparse_output=True, drop='first')
X_cat_sparse = encoder.fit_transform(df[cat_cols])

# ---------------------------
# Step 4: Combine numeric and sparse features
# ---------------------------
# Exclude categorical columns and target
X_numeric = df.drop(columns=cat_cols + ['ETA_actual_min']).apply(pd.to_numeric, errors='coerce').fillna(0)
X_numeric_values = X_numeric.values.astype(np.float32)  # float32 to save memory

# Combine numeric and categorical sparse matrices
X_sparse = hstack([X_numeric_values, X_cat_sparse])

# Target
y = df['ETA_actual_min'].values.astype(np.float32)

# ---------------------------
# Step 5: Train/Test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_sparse, y, test_size=0.2, random_state=42
)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# ---------------------------
# Step 6: Save preprocessed datasets and encoder
# ---------------------------
joblib.dump(X_train, r'D:\Users\Vidhya R\Desktop\AeroAI\data\X_train.pkl')
joblib.dump(X_test, r'D:\Users\Vidhya R\Desktop\AeroAI\data\X_test.pkl')
joblib.dump(y_train, r'D:\Users\Vidhya R\Desktop\AeroAI\data\y_train.pkl')
joblib.dump(y_test, r'D:\Users\Vidhya R\Desktop\AeroAI\data\y_test.pkl')
joblib.dump(encoder, r'D:\Users\Vidhya R\Desktop\AeroAI\models\encoder.pkl')

print("Preprocessed datasets and encoder saved successfully!")
