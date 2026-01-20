import joblib
import pandas as pd

model = joblib.load("churn_model_rf.pkl")
features = joblib.load("feature_columns.pkl")

importance = model.feature_importances_

df = pd.DataFrame({
    "feature": features,
    "importance": importance
}).sort_values(by="importance", ascending=False)

print(df.head(10))
