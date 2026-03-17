import joblib
import numpy as np

model = joblib.load("model/fraud_model.pkl")

def predict_transaction(data):
    data = np.array(data).reshape(1, -1)
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]
    return prediction, probability