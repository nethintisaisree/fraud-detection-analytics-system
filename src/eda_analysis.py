import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# load dataset
df = pd.read_csv("dataset/creditcard.csv")

# count fraud vs normal
counts = df["Class"].value_counts()

print(counts)

print("Fraud Percentage:", (counts[1]/len(df))*100)

# plot fraud vs normal transactions
sns.countplot(x="Class", data=df)

plt.title("Fraud vs Normal Transactions")
plt.xlabel("Transaction Type (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.show()

# transaction amount distribution
plt.figure(figsize=(8,5))

sns.histplot(df["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.show()