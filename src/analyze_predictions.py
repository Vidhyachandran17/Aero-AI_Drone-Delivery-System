# analyze_predictions.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------
# Step 1: Load predictions
# ---------------------------
pred_file = os.path.join('data', 'drone_delivery_predictions.csv')

if not os.path.exists(pred_file):
    raise FileNotFoundError(f"Prediction file not found: {pred_file}")

df = pd.read_csv(pred_file)

print("Predictions loaded successfully!\n")
print("First 5 rows:")
print(df.head())

# ---------------------------
# Step 2: Calculate error metrics
# ---------------------------
df['error'] = df['ETA_predicted_min'] - df['ETA_actual_min']
df['abs_error'] = df['error'].abs()
df['error_percentage'] = df['abs_error'] / df['ETA_actual_min'] * 100

print("\nError statistics:")
print(df[['error', 'abs_error', 'error_percentage']].describe())

# ---------------------------
# Step 3: Visualize predicted vs actual ETA
# ---------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(x='ETA_actual_min', y='ETA_predicted_min', data=df, alpha=0.3)
plt.plot([0, df['ETA_actual_min'].max()], [0, df['ETA_actual_min'].max()], color='red', linestyle='--')
plt.xlabel("Actual ETA (min)")
plt.ylabel("Predicted ETA (min)")
plt.title("Predicted vs Actual ETA")
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# Step 4: Distribution of prediction errors
# ---------------------------
plt.figure(figsize=(8, 6))
sns.histplot(df['error'], bins=50, kde=True, color='orange')
plt.xlabel("Prediction Error (min)")
plt.title("Distribution of Prediction Errors")
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# Step 5: Error analysis by drone type
# ---------------------------
plt.figure(figsize=(10, 6))
sns.boxplot(x='drone_type', y='abs_error', data=df)
plt.xticks(rotation=45)
plt.ylabel("Absolute Error (min)")
plt.title("Prediction Error by Drone Type")
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# Step 6: Error analysis by distance
# ---------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(x='distance_km', y='abs_error', data=df, alpha=0.3)
plt.xlabel("Distance (km)")
plt.ylabel("Absolute Error (min)")
plt.title("Prediction Error vs Distance")
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# Step 7: Save analysis CSV
# ---------------------------
output_file = os.path.join('data', 'drone_delivery_analysis.csv')
df.to_csv(output_file, index=False)
print(f"\nMerged analysis saved to '{output_file}'")
