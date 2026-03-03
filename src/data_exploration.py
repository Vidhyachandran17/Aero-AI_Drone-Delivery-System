import pandas as pd

df = pd.read_csv(r'D:\Users\Vidhya R\Desktop\AeroAI\data\drone_delivery.csv')

print(df.head())
print(df.info())
print(df.describe())
