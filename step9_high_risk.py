import pandas as pd
import joblib
import numpy as np

model = joblib.load("churn_model_rf.pkl")

df = pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

X = df.drop(["customerID", "Churn"], axis=1)
X = pd.get_dummies(X, drop_first=True)

proba = model.predict_proba(X)[:, 1]
df["churn_prob"] = proba

threshold = np.percentile(proba, 90)
high_risk = df[df["churn_prob"] >= threshold]

print(high_risk[["customerID", "churn_prob"]].head())
print("High-risk users:", len(high_risk))
