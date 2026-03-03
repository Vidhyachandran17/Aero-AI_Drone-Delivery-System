# generate_insights.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ---------------------------
# Step 1: Load predictions
# ---------------------------
pred_file = 'data/drone_delivery_predictions.csv'
if not os.path.exists(pred_file):
    raise FileNotFoundError(f"{pred_file} not found. Run predict_eta.py first.")

df = pd.read_csv(pred_file)

# ---------------------------
# Step 2: Compute errors
# ---------------------------
df['abs_error'] = (df['ETA_actual_min'] - df['ETA_predicted_min']).abs()
df['error'] = df['ETA_actual_min'] - df['ETA_predicted_min']

print("Overall RMSE:", ((df['error'] ** 2).mean()) ** 0.5)
print("Mean Absolute Error:", df['abs_error'].mean())

# ---------------------------
# Step 3: Top 10 worst predictions
# ---------------------------
top_errors = df.sort_values('abs_error', ascending=False).head(10)
top_errors_file = 'data/top_10_errors.csv'
top_errors.to_csv(top_errors_file, index=False)
print(f"Top 10 errors saved to '{top_errors_file}'")

# ---------------------------
# Step 4: Summary by drone type
# ---------------------------
summary_drone = df.groupby('drone_type')['abs_error'].mean().reset_index().sort_values('abs_error', ascending=False)
summary_drone_file = 'data/error_summary_by_drone.csv'
summary_drone.to_csv(summary_drone_file, index=False)
print(f"Error summary by drone type saved to '{summary_drone_file}'")

# ---------------------------
# Step 5: Summary by traffic condition
# ---------------------------
summary_traffic = df.groupby('traffic_condition')['abs_error'].mean().reset_index().sort_values('abs_error', ascending=False)
summary_traffic_file = 'data/error_summary_by_traffic.csv'
summary_traffic.to_csv(summary_traffic_file, index=False)
print(f"Error summary by traffic condition saved to '{summary_traffic_file}'")

# ---------------------------
# Step 6: Visualizations
# ---------------------------
sns.set(style="whitegrid")

# Error by Drone Type
plt.figure(figsize=(10,6))
sns.barplot(x='drone_type', y='abs_error', data=summary_drone)
plt.title('Average Absolute Error by Drone Type')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('data/error_by_drone_type.png')
plt.close()

# Error by Traffic Condition
plt.figure(figsize=(8,5))
sns.barplot(x='traffic_condition', y='abs_error', data=summary_traffic)
plt.title('Average Absolute Error by Traffic Condition')
plt.tight_layout()
plt.savefig('data/error_by_traffic_condition.png')
plt.close()

# Error Distribution
plt.figure(figsize=(10,6))
sns.histplot(df['abs_error'], bins=50, kde=True)
plt.title('Distribution of Absolute Errors')
plt.xlabel('Absolute Error (minutes)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('data/error_distribution.png')
plt.close()

print("Visualizations saved in 'data/' folder.")

print("Insights generation complete!")
