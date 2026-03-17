import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# load dataset
df = pd.read_csv("dataset/creditcard.csv")

# initialize scaler
scaler = StandardScaler()

# scale Amount and Time
df["scaled_amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1,1))
df["scaled_time"] = scaler.fit_transform(df["Time"].values.reshape(-1,1))

# drop original columns
df = df.drop(["Amount", "Time"], axis=1)

print(df.head())

# separate features and labels
X = df.drop("Class", axis=1)
y = df["Class"]

print("Features shape:", X.shape)
print("Labels shape:", y.shape)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# apply SMOTE to training data
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print("Before SMOTE:", y_train.value_counts())
print("After SMOTE:", y_train_resampled.value_counts())