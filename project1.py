import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Sample dataset (Replace with Kaggle CSV: pd.read_csv("StudentsPerformance.csv"))
np.random.seed(42)
n = 200
data = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, n),
    "attendance_pct": np.random.uniform(55, 100, n),
    "prev_score": np.random.uniform(40, 95, n),
    "test_prep": np.random.choice([0, 1], n),
})
# Target score with realistic noise
data["final_score"] = (
    0.45 * data["prev_score"]
    + 2.8 * data["study_hours"]
    + 0.2 * data["attendance_pct"]
    + 4.5 * data["test_prep"]
    + np.random.normal(0, 4, n)
).clip(0, 100)

# 2. Split features and target
X = data[["study_hours", "attendance_pct", "prev_score", "test_prep"]]
y = data["final_score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train & compare 2 models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
}

print("=== Model Comparison ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"{name:20s} | MAE: {mae:.2f} | R2: {r2:.3f}")

# 4. Simple error analysis on best model
best = models["Linear Regression"]
test_results = X_test.copy()
test_results["actual"] = y_test.values
test_results["predicted"] = best.predict(X_test)
test_results["abs_error"] = (test_results["actual"] - test_results["predicted"]).abs()
print("\nTop 5 Largest Prediction Errors:")
print(test_results.sort_values("abs_error", ascending=False).head(5).round(2))