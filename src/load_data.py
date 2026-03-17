import pandas as pd

# load dataset
df = pd.read_csv("dataset/creditcard.csv")

# show first rows
print("First 5 rows:")
print(df.head())

# dataset size
print("\nDataset shape:", df.shape)

# column names
print("\nColumns:")
print(df.columns)

# dataset information
print("\nDataset Info:")
print(df.info())

# check fraud vs normal transactions
print("\nFraud vs Normal Transactions:")
print(df["Class"].value_counts())

# check for missing values
print("\nMissing Values:")
print(df.isnull().sum())