import pandas as pd

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

# Inspect data
print(df.head())
print(df.info())
print(df.describe())