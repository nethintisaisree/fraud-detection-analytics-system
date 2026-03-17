💳 CREDIT CARD FRAUD DETECTION SYSTEM

📌 Overview :

This project is a machine learning-based system designed to detect fraudulent credit card transactions. It analyzes transaction data and predicts whether a transaction is legitimate or fraudulent using a trained classification model.

The system includes a fully interactive dashboard built with Streamlit for real-time analysis and visualization.

---

🚀 Features :

- 📊 Real-time fraud detection dashboard
- 🤖 Machine Learning model (Logistic Regression)
- ⚖️ Handles class imbalance using SMOTE
- 📈 Performance metrics: Accuracy, Precision, Recall, F1-score
- 🔍 Transaction-level prediction analysis
- 🎯 Feature importance explanation for predictions
- 🎲 Random fraud transaction testing

---

🧠 Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Imbalanced-learn (SMOTE)

---

📂 Project Structure

Fraud Detection Project/
│
├── dashboard/
│   └── app.py
│
├── dataset/
│   └── creditcard.csv
│
├── model/
│   └── fraud_model.pkl
│
├── src/
│   ├── eda_analysis.py
│   ├── load_data.py
│   ├── preprocess_data.py
│   ├── clean_model.py
│   └── predict.py
│
├── venv/                  # Virtual environment (ignored in Git)
│
├── .gitignore
├── requirements.txt
└── README.md

---

⚙️ How to Run

1. Clone the repository

git clone <your-repo-link>
cd fraud_detection_project

2. Install dependencies

pip install -r requirements.txt

3. Run the dashboard

streamlit run dashboard/app.py

---

📊 Model Performance

- Accuracy: 97.46%
- Precision: 0.060
- Recall: 0.925
- F1 Score: 0.113

⚠️ Note:

The model is optimized for high recall, ensuring most fraudulent transactions are detected, even if it increases false positives. This is critical in real-world fraud detection systems where missing fraud is more costly.

---

📈 Dataset

- Source: Kaggle Credit Card Fraud Detection Dataset
- Total Transactions: 284,807
- Fraud Cases: 492 (Highly imbalanced dataset)

---

💡 Future Improvements

- Use advanced models (Random Forest, XGBoost)
- Implement real-time API deployment (Flask/FastAPI)
- Add SHAP for better explainability
- Improve precision using threshold tuning

---

👤 Author

NETHINTI SAISREE.

---

🔥 Conclusion

This project demonstrates the practical application of machine learning in financial fraud detection, combining data preprocessing, model training, evaluation, and deployment into an interactive system.