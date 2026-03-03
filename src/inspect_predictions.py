import pandas as pd

df = pd.read_csv('data/drone_delivery_predictions.csv')
print("First 5 predictions:")
print(df.head())

print("\nPrediction statistics:")
print(df['ETA_predicted_min'].describe())
