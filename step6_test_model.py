import pandas as pd
import joblib

model = joblib.load("churn_model.pkl")

df = pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

X = df.drop(["customerID", "Churn"], axis=1)
X = pd.get_dummies(X, drop_first=True)

proba = model.predict_proba(X)[:5]
print(proba)
