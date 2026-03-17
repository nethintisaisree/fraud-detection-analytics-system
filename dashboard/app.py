import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
from src.predict import predict_transaction
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ------------------- PAGE CONFIG -------------------

st.set_page_config(page_title="Credit Card Fraud Detection System", layout="wide")

# ------------------- TITLE -------------------

st.title("Credit Card Fraud Detection Dashboard")
st.write("Detect fraudulent transactions using machine learning with real-time analysis and explainability.")

# ------------------- LOAD DATA -------------------

data = pd.read_csv("dataset/creditcard.csv")
model = joblib.load("model/fraud_model.pkl")

scaler = StandardScaler()

# Apply same preprocessing as training
data["scaled_amount"] = scaler.fit_transform(data["Amount"].values.reshape(-1,1))
data["scaled_time"] = scaler.fit_transform(data["Time"].values.reshape(-1,1))

data = data.drop(["Amount", "Time"], axis=1)

# ------------------- MODEL PERFORMANCE METRICS -------------------

st.subheader("Model Performance Metrics")

accuracy = 0.9746
total_cases = len(data)
fraud_cases = data["Class"].sum()
fraud_rate = (fraud_cases / total_cases) * 100

# predictions for metrics
y_true = data["Class"]
X_all = data.drop("Class", axis=1)
y_pred = model.predict(X_all)

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Accuracy", f"{accuracy*100:.2f}%")
with col2:
    st.metric("Total Transactions", total_cases)
with col3:
    st.metric("Fraud Transactions", f"{fraud_cases} ({fraud_rate:.2f}%)")

col4, col5, col6 = st.columns(3)
with col4:
    st.metric("Precision", f"{precision:.3f}")
with col5:
    st.metric("Recall", f"{recall:.3f}")
with col6:
    st.metric("F1 Score", f"{f1:.3f}")

# ------------------- DATASET PREVIEW -------------------

st.subheader("Transaction Preview")
st.write(data.head(10))

# ------------------- TRANSACTION DISTRIBUTION -------------------

st.subheader("Transaction Distribution")
fraud_count = data["Class"].value_counts()
st.bar_chart(fraud_count)

# ------------------- MANUAL TRANSACTION -------------------

st.subheader("Analyze Selected Transaction")

transaction_id = st.number_input(
    "Select Transaction Row",
    min_value=0,
    max_value=total_cases - 1,
    value=0
)

transaction = data.iloc[transaction_id]
X = transaction.drop("Class").values

if st.button("Analyze Selected Transaction"):

    prediction, probability = predict_transaction(X)
    actual = transaction["Class"]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠ Fraudulent Transaction Detected")
    else:
        st.success("✅ Transaction is Legitimate")

    st.write("Fraud Probability:", round(probability, 3))
    st.write("Actual Label:", actual)

    if prediction == actual:
        st.success("Model Prediction: Correct")
    else:
        st.warning("Model Prediction: Incorrect")

    # -------- FEATURE EXPLANATION --------

    st.subheader("Top 3 Features Contributing to Prediction")

    coef = model.coef_[0]
    top_features = np.argsort(np.abs(coef))[-3:][::-1]
    
    feature_columns = data.drop("Class", axis=1).columns
    
    top_feature_names = [feature_columns[i] for i in top_features]
    top_feature_values = [transaction[feature_columns[i]] for i in top_features]
    top_feature_coefs = [coef[i] for i in top_features]

    for name, val, c in zip(top_feature_names, top_feature_values, top_feature_coefs):
        st.write(f"{name}: {val} (Coefficient: {round(c,3)})")

    st.info("These features include anonymized PCA components and scaled transaction attributes influencing the model's prediction.")

    st.bar_chart(
        pd.DataFrame({
            "Feature": top_feature_names,
            "Coefficient": top_feature_coefs
        }).set_index("Feature")
    )

# ------------------- RANDOM FRAUD TEST -------------------

st.subheader("Random Fraud Test")

if st.button("Test Random Fraud Transaction"):

    fraud_rows = data[data["Class"] == 1]
    random_row = fraud_rows.sample(1)

    st.write("Transaction Details:")
    st.write(random_row)

    X_fraud = random_row.drop("Class", axis=1).values[0]
    actual = random_row["Class"].values[0]

    prediction, probability = predict_transaction(X_fraud)

    st.subheader("Fraud Test Result")

    if prediction == 1:
        st.error("⚠ Fraudulent Transaction Detected")
    else:
        st.success("✅ Transaction is Legitimate")

    st.write("Fraud Probability:", round(probability, 3))
    st.write("Actual Label:", actual)

    if prediction == actual:
        st.success("Model Prediction: Correct")
    else:
        st.warning("Model Prediction: Incorrect")

    # -------- FEATURE EXPLANATION --------

    st.subheader("Top 3 Features Contributing to Prediction")

    coef = model.coef_[0]
    top_features = np.argsort(np.abs(coef))[-3:][::-1]

    feature_columns = data.drop("Class", axis=1).columns

    top_feature_names = [feature_columns[i] for i in top_features]
    top_feature_values = [transaction[feature_columns[i]] for i in top_features]
    top_feature_coefs = [coef[i] for i in top_features]

    for name, val, c in zip(top_feature_names, top_feature_values, top_feature_coefs):
        st.write(f"{name}: {val} (Coefficient: {round(c,3)})")

    st.info("These features include anonymized PCA components and scaled transaction attributes influencing the model's prediction.")

    st.bar_chart(
        pd.DataFrame({
            "Feature": top_feature_names,
            "Coefficient": top_feature_coefs
        }).set_index("Feature")
    )