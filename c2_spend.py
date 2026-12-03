
from pathlib import Path
from itertools import combinations
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pandas as pd

# --------------------------------------------------
# 1. Load clean subscriber data
# --------------------------------------------------

subscribers = pd.read_csv(
    Path("data/clean/subscribers.csv")
)

# --------------------------------------------------
# 2. Select viewing-related features
# --------------------------------------------------

VIEWING_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

viewing_data = subscribers[VIEWING_FEATURES]

# --------------------------------------------------
# 3. Calculate correlation matrix
# --------------------------------------------------

correlation_matrix = viewing_data.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3).to_string())

# --------------------------------------------------
# 4. Identify highly correlated pairs
# --------------------------------------------------

print("\n========== PAIRS WITH ABSOLUTE CORRELATION > 0.9 ==========")

for feature_1, feature_2 in combinations(VIEWING_FEATURES, 2):

    correlation = correlation_matrix.loc[feature_1, feature_2]

    if abs(correlation) > 0.9:
        print(
            f"{feature_1} <-> {feature_2}: "
            f"{correlation:.3f}"
        )

print("\nCorrelation analysis completed.")

# --------------------------------------------------
# 5. Prepare spend prediction dataset
# --------------------------------------------------

print("\n========== SPEND PREDICTION DATASET ==========")

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

TARGET = "next_cycle_recharge_inr"

# Use only subscribers who did not churn
spend_data = subscribers[
    subscribers["churned"] == 0
].copy()

X = spend_data[SPEND_FEATURES]
y = spend_data[TARGET]

print("Dataset shape:", spend_data.shape)
print("Feature count:", len(SPEND_FEATURES))
print("Target:", TARGET)

# --------------------------------------------------
# 6. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 7. Linear Regression
# --------------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

# --------------------------------------------------
# 8. Ridge Regression with GridSearchCV
# --------------------------------------------------

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": ALPHAS},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

ridge_best = ridge_search.best_estimator_
ridge_predictions = ridge_best.predict(X_test)

# --------------------------------------------------
# 9. Lasso Regression with GridSearchCV
# --------------------------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": ALPHAS},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

lasso_best = lasso_search.best_estimator_
lasso_predictions = lasso_best.predict(X_test)

# --------------------------------------------------
# 10. Evaluate all three models
# --------------------------------------------------

def evaluate_model(model_name, predictions):
    """Calculate test-set R2, MAE and RMSE for a spend model."""

    return {
        "model": model_name,
        "test_r2": r2_score(y_test, predictions),
        "test_mae": mean_absolute_error(y_test, predictions),
        "test_rmse": np.sqrt(mean_squared_error(y_test, predictions))
    }


results = [
    evaluate_model("Linear Regression", linear_predictions),
    evaluate_model("Ridge", ridge_predictions),
    evaluate_model("Lasso", lasso_predictions)
]

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 11. Display model comparison
# --------------------------------------------------

print("\n========== SPEND MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== RIDGE RESULTS ==========")
print("Best alpha:", ridge_search.best_params_["model__alpha"])
print("Best CV R2:", round(ridge_search.best_score_, 4))

print("\n========== LASSO RESULTS ==========")
print("Best alpha:", lasso_search.best_params_["model__alpha"])
print("Best CV R2:", round(lasso_search.best_score_, 4))

print("\nSpend prediction model comparison completed.")

# --------------------------------------------------
# 12. LASSO COEFFICIENT ANALYSIS
# --------------------------------------------------

print("\n========== LASSO COEFFICIENTS ==========")

lasso_coefficients = lasso_best.named_steps["model"].coef_

lasso_coefficient_df = pd.DataFrame({
    "feature": SPEND_FEATURES,
    "coefficient": lasso_coefficients
})

print(lasso_coefficient_df.to_string(index=False))

zero_features = lasso_coefficient_df.loc[
    lasso_coefficient_df["coefficient"] == 0,
    "feature"
].tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_features)

# --------------------------------------------------
# 13. COEFFICIENT STABILITY EXPERIMENT
# --------------------------------------------------

print("\n========== COEFFICIENT STABILITY EXPERIMENT ==========")

linear_coefficients = []
ridge_coefficients = []

# Find the position of hours_watched_per_week
hours_index = SPEND_FEATURES.index("hours_watched_per_week")

for seed in range(5):

    # Take a random 80% subsample of training rows
    X_sample = X_train.sample(
        frac=0.8,
        random_state=seed
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression pipeline
    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(X_sample, y_sample)

    linear_coef = linear_stability.named_steps["model"].coef_[
        hours_index
    ]

    linear_coefficients.append(linear_coef)

    # Ridge Regression pipeline with alpha=30
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(X_sample, y_sample)

    ridge_coef = ridge_stability.named_steps["model"].coef_[
        hours_index
    ]

    ridge_coefficients.append(ridge_coef)

    print(
        f"Seed {seed}: "
        f"Linear={linear_coef:.4f}, "
        f"Ridge={ridge_coef:.4f}"
    )


# Population standard deviation (ddof=0)
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nLinear Regression coefficient standard deviation:", round(linear_std, 4))
print("Ridge coefficient standard deviation:", round(ridge_std, 4))

assert ridge_std < linear_std

print("\nRidge has more stable coefficients than Linear Regression.")

# --------------------------------------------------
# 14. REVENUE AT RISK
# --------------------------------------------------

print("\n========== REVENUE AT RISK ==========")

# Load Part B test predictions
test_scores = pd.read_csv("outputs/test_scores.csv")

# Load Part C subscriber segments
segments = pd.read_csv("outputs/segments.csv")

# Retrieve all 480 Part B test subscribers
priority_data = test_scores.merge(
    subscribers[["subscriber_id"] + SPEND_FEATURES],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge for all 480 subscribers,
# including subscribers who actually churned.
priority_data["predicted_next_recharge_inr"] = ridge_best.predict(
    priority_data[SPEND_FEATURES]
)

# Attach segment names
priority_data = priority_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Calculate revenue at risk
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Select the 15 subscribers with the highest revenue at risk
retention_priority = priority_data.nlargest(
    15,
    "revenue_at_risk_inr"
)[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
].copy()

# Export the priority list
priority_path = Path("outputs/retention_priority.csv")

retention_priority.to_csv(
    priority_path,
    index=False
)

# Summary
total_revenue_at_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churners = int(
    retention_priority["churned"].sum()
)

print("Priority list saved to:", priority_path)
print("Number of subscribers:", len(retention_priority))

print("\nTop 15 retention priority subscribers:")
print(retention_priority.round(3).to_string(index=False))

print("\nTotal revenue at risk: INR", round(total_revenue_at_risk, 2))
print("Subscribers who actually churned:", actual_churners)

# Validation
assert len(test_scores) == 480
assert len(retention_priority) == 15
assert retention_priority["subscriber_id"].is_unique
assert retention_priority["segment_name"].notna().all()
assert actual_churners >= 9

print("\nRevenue-at-risk export verification passed.")
