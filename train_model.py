import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
 mean_absolute_error,
 mean_squared_error,
 r2_score
)
DATA_PATH = "dataset/student_data.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"
FEATURES = [
 "study_hours",
 "attendance",
 "previous_marks",
 "assignment_score",
 "sleep_hours"
]
TARGET = "final_marks"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
df = pd.read_csv(DATA_PATH)
# Validate that all required columns exist.
required_columns = FEATURES + [TARGET]
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")
# Keep required columns and remove incomplete/duplicate rows.
df = df[required_columns].dropna().drop_duplicates()
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
 X, y, test_size=0.20, random_state=42
)
model = RandomForestRegressor(
 n_estimators=150,
 max_depth=None,
 random_state=42,
 n_jobs=-1
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)
print("\\n--- Model Evaluation ---")
print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 : {r2:.3f}")
# Save the trained model and exact feature order.
joblib.dump(model, f"{MODEL_DIR}/student_model.pkl")
joblib.dump(FEATURES, f"{MODEL_DIR}/model_features.pkl")
metrics = {
 "MAE": float(mae),
 "MSE": float(mse),
 "RMSE": float(rmse),
 "R2": float(r2),
 "test_rows": int(len(y_test))
}
with open(f"{MODEL_DIR}/evaluation_metrics.json", "w") as file:
 json.dump(metrics, file, indent=4)
# Actual versus predicted plot.
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=predictions)
plt.plot([0, 100], [0, 100], linestyle="--")
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")
plt.xlim(0, 100)
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/actual_vs_predicted.png", dpi=150)
plt.close()
# Feature importance plot.
importance = pd.DataFrame({
 "feature": FEATURES,
 "importance": model.feature_importances_
}).sort_values("importance", ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(data=importance, x="importance", y="feature")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/feature_importance.png", dpi=150)
plt.close()
print("\\nModel, feature names and metrics saved successfully.")
print(importance.to_string(index=False))