# src/visualize_predictions.py

import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------------------------
# Step 0: Load predictions
# ---------------------------
pred_file = 'data/drone_delivery_predictions.csv'
df = pd.read_csv(pred_file)

# Create folder for plots if it doesn't exist
plots_dir = 'plots'
os.makedirs(plots_dir, exist_ok=True)

# ---------------------------
# Step 1: Scatter plot: Predicted vs Actual
# ---------------------------
plt.figure(figsize=(8, 6))
plt.scatter(df['ETA_actual_min'], df['ETA_predicted_min'], alpha=0.3, color='teal', label='All predictions')

# Highlight top 10 worst predictions (largest absolute errors)
df['abs_error'] = (df['ETA_predicted_min'] - df['ETA_actual_min']).abs()
top_errors = df.nlargest(10, 'abs_error')
plt.scatter(top_errors['ETA_actual_min'], top_errors['ETA_predicted_min'], color='red', s=50, label='Top 10 errors')

plt.plot([0, max(df['ETA_actual_min'])], [0, max(df['ETA_actual_min'])], 'r--', lw=2)
plt.xlabel('Actual ETA (min)')
plt.ylabel('Predicted ETA (min)')
plt.title('Predicted vs Actual ETA with Top 10 Errors Highlighted')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'predicted_vs_actual_top_errors.png'))
plt.show()

# ---------------------------
# Step 2: Residual (Error) Histogram
# ---------------------------
plt.figure(figsize=(8, 6))
plt.hist(df['ETA_predicted_min'] - df['ETA_actual_min'], bins=50, color='orange', edgecolor='black', alpha=0.7)
plt.xlabel('Prediction Error (Predicted - Actual)')
plt.ylabel('Frequency')
plt.title('Residual Error Distribution')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'error_histogram.png'))
plt.show()

# ---------------------------
# Step 3: Print basic error stats
# ---------------------------
df['error'] = df['ETA_predicted_min'] - df['ETA_actual_min']
print("Prediction Error Statistics:")
print(df['error'].describe())

# ---------------------------
# Step 4: Optional: Show top 10 worst predictions
# ---------------------------
print("\nTop 10 worst predictions (largest absolute errors):")
print(top_errors[['order_id', 'ETA_actual_min', 'ETA_predicted_min', 'abs_error']])
