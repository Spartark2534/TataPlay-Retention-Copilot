
"""b1_churn.py — Part B: Subscriber churn prediction."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from features import (
    build_subscriber_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
)


RANDOM_STATE = 42

DATA_DIR = Path("data/clean")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load data and build modelling table
# --------------------------------------------------

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

df = build_subscriber_features(subscribers, recharges)

X = df[FEATURE_COLUMNS].copy()
y = df["churned"].copy()

print("Modelling table:", df.shape)
print("Churn distribution:")
print(y.value_counts().sort_index())


# --------------------------------------------------
# 2. Train / validation / test split
# --------------------------------------------------

# First reserve 20% as the final test set.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

# Split the remaining 80% into training and validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=RANDOM_STATE,
)

print("\nDataset split:")
print("Training:", X_train.shape, "| Churners:", int(y_train.sum()))
print("Validation:", X_val.shape, "| Churners:", int(y_val.sum()))
print("Test:", X_test.shape, "| Churners:", int(y_test.sum()))


# --------------------------------------------------
# 3. Preprocessing pipeline
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ]
)

print("\nPreprocessing pipeline created.")

# --------------------------------------------------
# 4. Baseline and initial model comparison
# --------------------------------------------------

def evaluate_model(name, model, X_eval, y_eval):
    """Evaluate a classifier and return its validation metrics."""

    predictions = model.predict(X_eval)

    return {
        "model": name,
        "accuracy": accuracy_score(y_eval, predictions),
        "precision": precision_score(
            y_eval, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_eval, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_eval, predictions, zero_division=0
        ),
    }


models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

results = []

# Baseline: always predict the majority class (stays).
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

results.append(
    evaluate_model("Baseline", baseline, X_val, y_val)
)

# Train each model using a separate copy of the preprocessor.
for name, classifier in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    results.append(
        evaluate_model(name, pipeline, X_val, y_val)
    )

    print(f"\n{name}")
    print(classification_report(
        y_val,
        pipeline.predict(X_val),
        zero_division=0,
    ))

    # Keep fitted pipelines for later experiments.
    models[name] = pipeline


results_df = pd.DataFrame(results)

print("\nInitial validation comparison:")
print(results_df.round(3).to_string(index=False))

# --------------------------------------------------
# 5. Data leakage experiment
# --------------------------------------------------

print("\n========== DATA LEAKAGE EXPERIMENT ==========")

# Build a separate feature table containing the two
# columns that must NOT be used for churn prediction.
X_leak = df[FEATURE_COLUMNS].copy()

X_leak["closure_request_logged"] = (
    subscribers["closure_request_logged"].values
)

X_leak["next_cycle_recharge_inr"] = (
    subscribers["next_cycle_recharge_inr"].values
)

leak_numeric = NUMERIC_FEATURES + [
    "next_cycle_recharge_inr"
]

leak_categorical = CATEGORICAL_FEATURES + [
    "closure_request_logged"
]

# Split using the same settings as the approved model.
X_leak_train_val, X_leak_test, y_leak_train_val, y_leak_test = (
    train_test_split(
        X_leak,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
)

X_leak_train, X_leak_val, y_leak_train, y_leak_val = (
    train_test_split(
        X_leak_train_val,
        y_leak_train_val,
        test_size=0.25,
        stratify=y_leak_train_val,
        random_state=RANDOM_STATE,
    )
)

# Build preprocessing for the leakage experiment.
leak_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            leak_numeric,
        ),
        (
            "categorical",
            categorical_pipeline,
            leak_categorical,
        ),
    ]
)

leak_model = Pipeline(
    steps=[
        ("preprocessor", clone(leak_preprocessor)),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

leak_model.fit(X_leak_train, y_leak_train)

# Evaluate both models on their corresponding validation data.
leak_predictions = leak_model.predict(X_leak_val)

without_leakage = models["Random Forest"]

without_metrics = evaluate_model(
    "Without leakage",
    without_leakage,
    X_val,
    y_val,
)

with_metrics = evaluate_model(
    "With leakage",
    leak_model,
    X_leak_val,
    y_leak_val,
)

leakage_results = pd.DataFrame([
    without_metrics,
    with_metrics,
])

print("\nRandom Forest comparison:")
print(leakage_results.round(3).to_string(index=False))

# --------------------------------------------------
# 6. Decision Tree depth analysis
# --------------------------------------------------

print("\n========== DECISION TREE DEPTH ANALYSIS ==========")

depth_results = []

for depth in range(1, 11):

    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=depth,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    tree_pipeline.fit(X_train, y_train)

    train_predictions = tree_pipeline.predict(X_train)
    val_predictions = tree_pipeline.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "train_accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "validation_accuracy": accuracy_score(
            y_val, val_predictions
        ),
        "validation_f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
    })

depth_df = pd.DataFrame(depth_results)

print(depth_df.round(3).to_string(index=False))

best_depth_row = depth_df.loc[
    depth_df["validation_f1"].idxmax()
]

print("\nBest depth by validation F1:")
print(best_depth_row.to_string())

# --------------------------------------------------
# 7. Hyperparameter tuning
# --------------------------------------------------

print("\n========== HYPERPARAMETER TUNING ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# Logistic Regression tuning
logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

logistic_grid = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid={
        "classifier__C": [0.01, 0.1, 1, 10, 100],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True,
)

logistic_grid.fit(X_train, y_train)

print("\nLogistic Regression:")
print("Best parameters:", logistic_grid.best_params_)
print("Best CV F1:", round(logistic_grid.best_score_, 3))

logistic_best_index = logistic_grid.best_index_
print(
    "CV F1 standard deviation:",
    round(
        logistic_grid.cv_results_["std_test_score"][
            logistic_best_index
        ],
        3,
    ),
)


# Random Forest tuning
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        (
            "classifier",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid={
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True,
)

rf_grid.fit(X_train, y_train)

print("\nRandom Forest:")
print("Best parameters:", rf_grid.best_params_)
print("Best CV F1:", round(rf_grid.best_score_, 3))

rf_best_index = rf_grid.best_index_
print(
    "CV F1 standard deviation:",
    round(
        rf_grid.cv_results_["std_test_score"][
            rf_best_index
        ],
        3,
    ),
)

# Retain the best fitted models for validation threshold selection.
logistic_best = logistic_grid.best_estimator_
rf_best = rf_grid.best_estimator_

# --------------------------------------------------
# 8. Threshold selection using business cost
# --------------------------------------------------

print("\n========== THRESHOLD SELECTION ==========")

COST_MISSED_CHURN = 1200
COST_UNNECESSARY_OFFER = 300

THRESHOLDS = np.round(
    np.arange(0.10, 0.901, 0.05), 2
)


def find_best_threshold(name, model, X_eval, y_eval):
    """Find the threshold with minimum business cost."""

    probabilities = model.predict_proba(X_eval)[:, 1]

    rows = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_eval,
            predictions,
            labels=[0, 1],
        ).ravel()

        cost = (
            COST_MISSED_CHURN * fn
            + COST_UNNECESSARY_OFFER * fp
        )

        rows.append({
            "model": name,
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision_score(
                y_eval, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_eval, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_eval, predictions, zero_division=0
            ),
            "cost_inr": cost,
        })

    results = pd.DataFrame(rows)

    best = results.loc[results["cost_inr"].idxmin()]

    print(f"\n{name} threshold results:")
    print(results.round(3).to_string(index=False))

    print("\nBest threshold:")
    print(best.to_string())

    return best, results


# Evaluate tuned Logistic Regression on validation data.
logistic_threshold, logistic_threshold_results = (
    find_best_threshold(
        "Logistic Regression",
        logistic_best,
        X_val,
        y_val,
    )
)

# Evaluate tuned Random Forest on validation data.
rf_threshold, rf_threshold_results = find_best_threshold(
    "Random Forest",
    rf_best,
    X_val,
    y_val,
)


# Select the model with the lowest validation business cost.
if logistic_threshold["cost_inr"] <= rf_threshold["cost_inr"]:
    selected_model = logistic_best
    selected_model_name = "Logistic Regression"
    selected_threshold = float(logistic_threshold["threshold"])
    selected_validation_cost = int(logistic_threshold["cost_inr"])
else:
    selected_model = rf_best
    selected_model_name = "Random Forest"
    selected_threshold = float(rf_threshold["threshold"])
    selected_validation_cost = int(rf_threshold["cost_inr"])


print("\n========== SELECTED MODEL ==========")
print("Model:", selected_model_name)
print("Threshold:", selected_threshold)
print("Validation business cost: INR", selected_validation_cost)

# --------------------------------------------------
# 9. Final test evaluation — run only after selection
# --------------------------------------------------

print("\n========== FINAL TEST EVALUATION ==========")

test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
).ravel()

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

test_cost = (
    COST_MISSED_CHURN * fn
    + COST_UNNECESSARY_OFFER * fp
)

no_action_cost = COST_MISSED_CHURN * int(y_test.sum())

offer_everyone_cost = (
    COST_UNNECESSARY_OFFER * int((y_test == 0).sum())
)

print("Selected model:", selected_model_name)
print("Threshold:", selected_threshold)
print("Confusion matrix: TN, FP, FN, TP =", tn, fp, fn, tp)
print("Accuracy:", round(test_accuracy, 3))
print("Precision:", round(test_precision, 3))
print("Recall:", round(test_recall, 3))
print("F1:", round(test_f1, 3))
print("Model business cost: INR", test_cost)
print("No-action cost: INR", no_action_cost)
print("Offer-everyone cost: INR", offer_everyone_cost)

# Acceptance checks from the project brief.
assert test_cost <= 0.60 * no_action_cost, (
    "Model cost exceeds 60% of the no-action cost."
)

assert test_recall >= 0.55, "Test recall is below 0.55."

assert test_f1 >= 0.50, "Test F1 is below 0.50."

print("\nAll final model acceptance checks passed.")
# --------------------------------------------------
# 10. MODEL INTERPRETATION
# --------------------------------------------------

print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

# Get transformed feature names
preprocessor = rf_best.named_steps["preprocessor"]
feature_names = preprocessor.get_feature_names_out()

# Get feature importance values
rf_importances = rf_best.named_steps["classifier"].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_importances
})

# Display top 10 features
importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print(importance_df.head(10).to_string(index=False))


print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")

# Get transformed feature names
lr_preprocessor = logistic_best.named_steps["preprocessor"]
lr_feature_names = lr_preprocessor.get_feature_names_out()

# Get logistic regression coefficients
lr_coefficients = logistic_best.named_steps["classifier"].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

coefficient_df["effect"] = np.where(
    coefficient_df["coefficient"] > 0,
    "Increases churn likelihood",
    "Decreases churn likelihood"
)

coefficient_df["absolute_value"] = coefficient_df["coefficient"].abs()

coefficient_df = coefficient_df.sort_values(
    by="absolute_value",
    ascending=False
)

print(coefficient_df.head(10)[
    ["feature", "coefficient", "effect"]
].to_string(index=False))
# --------------------------------------------------
# 11. SAVE AND RELOAD FINAL MODEL
# --------------------------------------------------

print("\n========== SAVE AND RELOAD MODEL ==========")

model_path = OUTPUT_DIR / "churn_model.joblib"

# Save the selected pipeline
joblib.dump(selected_model, model_path)

print(f"Model saved to: {model_path}")

# Reload the saved model
loaded_model = joblib.load(model_path)

# Compare predictions before and after saving
original_probabilities = selected_model.predict_proba(X_test)[:, 1]
loaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

predictions_match = np.allclose(
    original_probabilities,
    loaded_probabilities
)

print("Predictions identical after reload:", predictions_match)

assert predictions_match, "Model reload verification failed!"

print("Model save and reload verification passed.")
# --------------------------------------------------
# 12. EXPORT TEST SCORES
# --------------------------------------------------

print("\n========== EXPORT TEST SCORES ==========")

# Retrieve subscriber IDs using the original test indices
test_subscriber_ids = subscribers.loc[
    X_test.index, "subscriber_id"
].values

test_scores = pd.DataFrame({
    "subscriber_id": test_subscriber_ids,
    "churn_probability": loaded_probabilities,
    "churned": y_test.values
})

test_scores_path = OUTPUT_DIR / "test_scores.csv"

test_scores.to_csv(test_scores_path, index=False)

print(f"Test scores saved to: {test_scores_path}")
print("Rows:", len(test_scores))

print("\nSample records:")
print(test_scores.head())

assert len(test_scores) == 480
assert test_scores["subscriber_id"].is_unique
assert test_scores["churn_probability"].between(0, 1).all()

print("\nTest scores export verification passed.")