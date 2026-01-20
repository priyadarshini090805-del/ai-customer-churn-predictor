import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("AI Customer Churn Predictor")

model = joblib.load("churn_model_rf.pkl")

df = pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

X = df.drop(["customerID", "Churn"], axis=1)
X = pd.get_dummies(X, drop_first=True)

proba = model.predict_proba(X)[:, 1]
df["Churn Probability"] = proba

threshold = np.percentile(proba, 90)
high_risk = df[df["Churn Probability"] >= threshold]

col1, col2, col3 = st.columns(3)
col1.metric("Total Customers", len(df))
col2.metric("Predicted Churn Rate", f"{df['Churn Probability'].mean():.2f}")
col3.metric("High Risk Users", len(high_risk))

st.subheader("High Risk Customers (Top 10%)")
st.dataframe(high_risk[["customerID", "Churn Probability"]])

st.subheader("All Customers")
st.dataframe(df[["customerID", "Churn Probability"]].head(50))
