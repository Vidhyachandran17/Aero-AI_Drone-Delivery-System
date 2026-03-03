# src/feature_importance.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import os

# ---------------------------
# Step 0: Load model and encoder
# ---------------------------
model = joblib.load('models/eta_model.pkl')
encoder = joblib.load('models/encoder.pkl')

# ---------------------------
# Step 1: Load numeric feature names
# ---------------------------
df = pd.read_csv('data/drone_delivery.csv')  # original dataset
cat_cols = ['drone_id', 'drone_type', 'climate_condition',
            'source_area', 'destination_area', 'traffic_condition']
numeric_cols = df.drop(columns=cat_cols + ['ETA_actual_min']).columns.tolist()

# ---------------------------
# Step 2: Get one-hot encoded categorical feature names
# ---------------------------
encoded_cat_cols = encoder.get_feature_names_out(cat_cols)

# ---------------------------
# Step 3: Combine feature names
# ---------------------------
all_features = np.concatenate([numeric_cols, encoded_cat_cols])

# ---------------------------
# Step 4: Get feature importances
# ---------------------------
importances = model.feature_importances_

# Create dataframe
feat_imp_df = pd.DataFrame({
    'feature': all_features,
    'importance': importances
}).sort_values(by='importance', ascending=False)

# ---------------------------
# Step 5: Save and plot top 20 features
# ---------------------------
os.makedirs('plots', exist_ok=True)
feat_imp_df.head(20).plot(kind='barh', x='feature', y='importance', figsize=(10, 8), color='skyblue', legend=False)
plt.gca().invert_yaxis()  # highest importance at top
plt.xlabel('Feature Importance')
plt.ylabel('Feature')
plt.title('Top 20 Features Affecting ETA Prediction')
plt.tight_layout()
plt.savefig('plots/top20_feature_importance.png')
plt.show()

# Save feature importances to CSV
feat_imp_df.to_csv('data/feature_importances.csv', index=False)
print("Top 20 feature importance plot saved to 'plots/top20_feature_importance.png'")
print("All feature importances saved to 'data/feature_importances.csv'")
