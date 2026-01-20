import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

y = df["Churn"].map({"Yes": 1, "No": 0})
X = df.drop(["customerID", "Churn"], axis=1)

X = pd.get_dummies(X, drop_first=True)

print(X.shape)
print(y.value_counts())
