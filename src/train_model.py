import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

# load dataset
df = pd.read_csv("dataset/creditcard.csv")

# scaling
scaler = StandardScaler()
df["scaled_amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1,1))
df["scaled_time"] = scaler.fit_transform(df["Time"].values.reshape(-1,1))

df = df.drop(["Amount", "Time"], axis=1)

# split features and labels
X = df.drop("Class", axis=1)
y = df["Class"]

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# SMOTE balancing
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# train logistic regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_resampled, y_train_resampled)

print("Model training completed")

# make predictions
y_pred = model.predict(X_test)

# accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# save the trained model
joblib.dump(model, "model/fraud_model.pkl")
print("Model saved successfully!")