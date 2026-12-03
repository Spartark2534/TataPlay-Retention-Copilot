# Tata Play Subscriber Retention & Support Copilot

## Overview

A capstone project built using synthetic and fictional data. The project addresses three subscriber-experience problems: unreliable subscriber and recharge exports, difficulty identifying subscribers likely to cancel and estimating their revenue at risk, and manual handling of customer-support tickets and policy questions.

The Subscriber Retention & Support Copilot combines four connected parts:

- **Part A — Data Foundation:** Audits, cleans and stores subscriber and recharge data in SQLite.
- **Part B — Churn Prediction:** Predicts subscriber churn using machine learning, avoiding data leakage and selecting a classification threshold using business costs.
- **Part C — Segmentation and Spend Prediction:** Groups subscribers, predicts next-cycle recharge amounts and ranks subscribers by estimated revenue at risk.
- **Part D — Support Copilot:** Classifies tickets, extracts structured ticket information, retrieves answers from policy documents and generates validated retention briefs.

All data is synthetic and fictional. The Tata Play brand is used only to frame the scenario; the data does not represent actual Tata Play subscribers, policies or prices. All monetary values are in Indian Rupees (INR).

**Environment:** Python 3.12.10 on Windows.

**Library versions:**

| Library | Version |
|---|---:|
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| pydantic | 2.14.4 |
| langchain-core | 1.8.4 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.3.0 |

## Reproduce

The project uses a Python virtual environment. The default language-model implementation uses the supplied offline `mock_llm.py`; no API key, paid service or hosted LLM is required.

Run the following commands from the repository root.

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate the environment.

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   Windows Command Prompt:

   ```cmd
   .venv\Scripts\activate.bat
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Generate the synthetic datasets:

   ```bash
   python generate_data.py
   ```

5. Run the Part A audit, cleaning and SQL analysis:

   ```bash
   python a1_audit.py
   python a2_clean.py
   python a3_sql.py
   ```

6. Run Part B churn prediction:

   ```bash
   python b1_churn.py
   ```

7. Run Part C segmentation and spend prediction:

   ```bash
   python c1_segments.py
   python c2_spend.py
   ```

8. Run the Part D LLM client demonstrations and ticket classification:

   ```bash
   python d1_llm_tests.py
   python d2_ticket_classifier.py
   ```

9. Run structured ticket extraction and policy retrieval:

   ```bash
   python d3_ticket_extraction.py
   python d4_policy_rag.py
   ```

10. Generate and validate the final retention briefs:

    ```bash
    python copilot.py
    ```

The scripts generate the clean datasets, SQLite database, trained models and Part A–D output files in the `data/` and `outputs/` directories.

The project uses fixed random seeds for reproducibility. The first execution of the sentence-transformers embedding model may require an internet connection to download and cache the model.

### Optional live LLM mode

The default configuration uses the offline mock implementation. An optional live endpoint mode is available through `llm_client.py`.

Set `LLM_MODE=live` and provide the API key through the environment variable expected by the client. The key must never be hardcoded or committed. No live endpoint is required to reproduce or evaluate this project.

## Part A — Data Foundation: Audit, Clean, Store and Query

### 1. Raw Data Audit

The raw audit was performed using pandas. It was read-only and did not modify the original datasets.

**Raw subscribers dataset**

Shape: **2,415 rows × 17 columns**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

Key subscriber findings:

- Total rows: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Missing age values: 99
- Ages outside the valid 10–100 range: 6
- Missing payment modes: 116
- Distinct raw city spellings: 22
- Distinct raw auto-renew values: 6
- Missing next-cycle recharge values: 516

**Raw recharges dataset**

Shape: **13,055 rows × 6 columns**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

Key recharge findings:

- Total rows: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Nonnumeric recharge amounts: 366
- Distinct raw status spellings: 6
- Orphan recharge rows: 10

### 2. Data Cleaning

**Subscribers**

- Removed 15 exact duplicate rows, leaving 2,400 subscribers.
- Standardised city names into seven cities.
- Standardised auto-renew values into `Yes` and `No`.
- Converted six impossible ages into missing values.
- Retained 104 missing age values and 114 missing payment modes.
- Retained `closure_request_logged` and `next_cycle_recharge_inr` in the cleaned dataset for their appropriate downstream uses.
- Identified 514 churned subscribers, representing a churn rate of 21.42%.

Cleaned city counts:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

Auto-renew counts:

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

**Recharges**

- Removed 60 exact duplicate rows.
- Removed 10 orphan rows.
- Retained 12,985 recharge rows.
- Converted status values to lowercase.
- Rebuilt 364 nonnumeric recharge amounts using the subscriber's monthly recharge amount.
- Parsed all 12,985 recharge dates.
- Successful recharge count: 11,442
- Failed recharge count: 1,422
- Pending recharge count: 121
- Total successful recharge amount: INR 6,457,573.

The raw dataset contained 366 nonnumeric amounts. Two affected rows were removed as duplicates or orphans before reconstruction, leaving 364 amounts to rebuild.

No missing values were imputed during Part A. Impossible ages were converted to missing values. Imputation was performed later in Part B, inside the preprocessing pipeline fitted on training data.

### 3. SQLite Database and SQL Queries

Created `data/tataplay.db` containing three tables:

| Table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

SQL queries were saved in `sql/queries.sql`.

**Q1: Revenue by plan**

| Plan | Revenue (INR) | Average recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The SQL result was cross-checked using pandas groupby aggregation.

**Q2: Subscribers who never successfully recharged**

Identified 76 subscribers with no successful recharge. Of these, 68 had zero tenure.

A `LEFT JOIN` with a `NULL` check was used to retain subscribers without matching successful recharge records. An `INNER JOIN` would exclude these subscribers.

**Q3: Ranking subscribers within each city**

Used `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()` to demonstrate ranking behaviour and ties.

Number of subscribers with `RANK() = 1`:

| City | Subscribers ranked first |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`RANK()` assigns the same rank to tied top spenders, so all tied first-place subscribers are included. `DENSE_RANK()` also assigns equal ranks to ties but does not leave gaps in subsequent rank numbers. `ROW_NUMBER()` assigns a unique row number to every record and returns exactly one first-place row per city when a deterministic tie-breaker is used.

For Kolkata, the first four rows were:

| Subscriber | Spend (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

**Q4: Running recharge total**

Calculated the running successful recharge total for subscriber `TP00010` using:

`SUM() OVER (ORDER BY recharge_date, recharge_id)`

The subscriber had five successful recharge rows, with a final running total of INR 2,490.

## Part B — Churn Prediction You Can Trust

### 1. Problem Framing

The business objective is to identify subscribers likely to cancel in April 2026 so that the retention desk can take proactive action.

| Item | Definition |
|---|---|
| Decision to support | Identify subscribers at risk of cancelling and prioritise retention intervention |
| Who acts | Retention desk |
| Action | Contact at-risk subscribers and consider suitable retention offers |
| Target column | `churned` |
| Target type | Binary categorical variable: 0 = stayed, 1 = churned |
| False Negative cost | INR 1,200 — missed churner and potential lost revenue |
| False Positive cost | INR 300 — unnecessary retention offer |

The target represents churn during April 2026. The available subscriber and recharge information is based on the observation period ending 31 March 2026.

### 2. Feature Engineering

A reusable feature engineering function was implemented in `features.py`:

`build_subscriber_features(subscribers, recharges, snapshot_date="2026-03-31")`

The function creates a modelling dataset using subscriber information and recharge history.

Generated features:

- `n_success_6m`: Number of successful recharges during the six-month observation window.
- `n_failed_6m`: Number of failed recharges during the six-month observation window.
- `recency_days`: Number of days since the subscriber's latest successful recharge.

The final dataset contains 12 numerical features and 4 categorical features.

**Numerical features:**

- `tenure_months`
- `age`
- `add_on_count`
- `monthly_recharge_inr`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`
- `n_success_6m`
- `n_failed_6m`
- `recency_days`

**Categorical features:**

- `city`
- `plan_id`
- `payment_mode`
- `auto_renew`

The target variable is `churned`.

The final modelling dataset contains 2,400 subscribers and 18 columns, including the subscriber ID and target.

Missing values were retained during feature engineering and handled later within the modelling pipeline. Subscribers without a successful recharge history received a missing recency value, while recharge counts were set to zero.

The leakage-related columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from churn prediction features.

### 3. Train, Validation and Test Split

The dataset was divided using stratified sampling with `random_state=42`.

| Dataset | Records | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Testing | 480 | 103 |
| **Total** | **2,400** | **514** |

The split was performed in two stages:

1. 80% training and validation data, and 20% test data.
2. The remaining 80% was divided into 75% training and 25% validation.

Stratification preserved the churn distribution across the three datasets.

The test dataset was kept separate from model selection, preprocessing decisions and threshold selection.

### 4. Preprocessing Pipeline

A `ColumnTransformer` was used to apply separate preprocessing to numerical and categorical features.

**Numerical preprocessing:**

- Missing values were replaced using median imputation.
- Features were standardised using `StandardScaler`.

**Categorical preprocessing:**

- Missing values were replaced using most-frequent imputation.
- Categories were encoded using `OneHotEncoder(handle_unknown="ignore")`.

All preprocessing was included inside scikit-learn pipelines. Imputation and scaling were fitted only on training data to avoid data leakage.

### 5. Initial Model Comparison

Four models were evaluated on the validation dataset:

- Dummy Classifier (baseline)
- Logistic Regression
- Decision Tree
- Random Forest

| Model | Validation Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Dummy Classifier | 0.785 | — | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 0.823 | 0.625 | 0.437 | 0.514 |

Logistic Regression initially achieved the highest F1 score among the trained models. Further tuning and threshold optimisation were performed before selecting the final model.

### 6. Data Leakage Demonstration

A separate experiment was performed to demonstrate the impact of data leakage.

Two Random Forest models were compared:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Without leakage features | 0.823 | 0.625 | 0.437 | 0.514 |
| With leakage features | 0.983 | 0.961 | 0.961 | 0.961 |

The leakage experiment included `closure_request_logged` and `next_cycle_recharge_inr`.

These features can reveal information related to the churn outcome and are therefore not valid predictors for a realistic churn model. The unusually high performance of the leakage model demonstrates why such features must be excluded.

### 7. Decision Tree Complexity Analysis

Decision Tree models with different maximum depths were evaluated to understand model complexity and overfitting.

The best validation F1 score was achieved at a maximum depth of 6.

| Maximum Depth | Training Accuracy | Validation Accuracy | Validation F1 |
|---:|---:|---:|---:|
| 1 | 0.815 | 0.777 | 0.434 |
| 2 | 0.832 | 0.810 | 0.413 |
| 3 | 0.839 | 0.806 | 0.408 |
| 4 | 0.844 | 0.800 | 0.422 |
| 5 | 0.862 | 0.796 | 0.529 |
| 6 | 0.883 | 0.798 | 0.545 |
| 7 | 0.908 | 0.777 | 0.488 |
| 8 | 0.924 | 0.752 | 0.489 |
| 9 | 0.944 | 0.758 | 0.468 |
| 10 | 0.957 | 0.746 | 0.440 |

Increasing tree depth improved training accuracy but eventually reduced validation performance, indicating overfitting.

### 8. Hyperparameter Tuning

GridSearchCV with five-fold stratified cross-validation was used to tune Logistic Regression and Random Forest.

**Logistic Regression:**

- C values tested: 0.01, 0.1, 1, 10, 100
- Best C: 100
- Best cross-validation F1: 0.507
- Standard deviation: 0.035

**Random Forest:**

- Number of estimators: 50, 100, 150
- Maximum depth: 3, 4, 5, 6, 8
- Maximum features: 3, 4, 5
- Total parameter combinations: 45
- Total cross-validation fits: 225
- Best parameters: `n_estimators=100`, `max_depth=8`, `max_features=5`
- Best cross-validation F1: 0.439
- Standard deviation: 0.061

### 9. Business-Based Threshold Selection

Instead of using the default classification threshold of 0.5, different probability thresholds were evaluated using a business cost function.

Assumed costs:

- False Negative (FN): INR 1,200
- False Positive (FP): INR 300

The total cost was calculated as:

`Total Cost = (1200 × FN) + (300 × FP)`

Validation results:

| Model | Selected Threshold | Precision | Recall | F1 Score | Business Cost |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 0.429 | 0.816 | 0.562 | INR 56,400 |
| Random Forest | 0.30 | 0.524 | 0.738 | 0.613 | INR 53,100 |

Random Forest with a threshold of 0.30 was selected because it achieved the lower validation business cost and higher validation F1 score.

### 10. Final Test Evaluation

The selected Random Forest model was evaluated on the untouched test dataset using the threshold of 0.30.

**Confusion matrix:**

| | Predicted Stay | Predicted Churn |
|---|---:|---:|
| Actual Stay | 310 | 67 |
| Actual Churn | 29 | 74 |

**Final test metrics:**

| Metric | Result |
|---|---:|
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1 Score | 0.607 |
| False Negatives | 29 |
| False Positives | 67 |
| Business Cost | INR 54,900 |

**Business cost comparison:**

| Strategy | Estimated Cost |
|---|---:|
| No retention action | INR 123,600 |
| Offer everyone | INR 113,100 |
| Selected Random Forest model | INR 54,900 |

The selected model reduced the estimated cost compared with both baseline strategies.

### 11. Feature Importance

The Random Forest model's most important features were:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196122 |
| recency_days | 0.090646 |
| tenure_months | 0.081846 |
| n_success_6m | 0.078591 |
| hd_hours_per_week | 0.066802 |

The number of recent support calls was the most influential feature in the model, followed by recharge recency and subscriber tenure.

Logistic Regression coefficients were also examined to understand the direction of feature relationships.

Some notable coefficients included:

- `auto_renew_Yes`: -1.323716
- `support_calls_90d`: +1.074682
- `city_Kolkata`: -0.567716
- `payment_mode_NetBanking`: -0.527773
- `tenure_months`: -0.511159

These coefficients describe learned associations in the training data, not causal effects.

### 12. Model Export and Reproducibility

The final trained Random Forest pipeline was saved to:

`outputs/churn_model.joblib`

Test predictions and actual labels were exported to:

`outputs/test_scores.csv`

The test score file contains 480 records with the following columns:

- `subscriber_id`
- `churn_probability`
- `churned`

The saved model was reloaded and its predictions were compared with the original predictions. Both produced identical results, confirming successful model persistence.

## Part C — Subscriber Segmentation and Spend Prediction

### 1. K-Means Subscriber Segmentation

K-Means clustering was performed using all 2,400 clean subscribers and three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardised using `StandardScaler`. K-Means was evaluated for K values from 2 to 8 using `n_init=10` and `random_state=42`.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

K=4 was selected as a balance between clustering quality and business interpretability. Although K=2 had the highest silhouette score, four clusters provided more useful subscriber groups for targeted retention actions. Inertia naturally decreases as the number of clusters increases, so it was considered alongside silhouette scores and business meaning.

### 2. Segment Profiles and Retention Strategies

Churn rate was used to describe the resulting clusters, not as an input to clustering.

| Segment ID | Segment Name | Subscribers | Avg. Tenure (Months) | Avg. Weekly Viewing Hours | Avg. Monthly Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget Casuals | 593 | 23.58 | 7.08 | 301.33 | 22.4% |
| 1 | Steady Mainstream | 543 | 34.16 | 22.24 | 559.73 | 13.4% |
| 2 | Premium Power Users | 480 | 34.20 | 33.64 | 942.32 | 10.6% |
| 3 | New At-Risk Subscribers | 784 | 6.32 | 14.85 | 513.51 | 32.8% |

**Recommended actions:**

- Budget Casuals: Offer affordable add-ons and personalised viewing recommendations.
- Steady Mainstream: Encourage auto-renewal and suitable plan upgrades.
- Premium Power Users: Reward loyalty with premium content and package benefits.
- New At-Risk Subscribers: Prioritise onboarding, service checks and targeted retention offers.

Segment 2 was identified as the Premium segment because it had the highest average recharge. Segment 3 was identified as the At-Risk segment because it had the highest churn rate.

Cluster IDs are arbitrary labels assigned by K-Means; the business names provide the interpretation.

The segmentation output was exported to `outputs/segments.csv`, containing 2,400 subscriber records.

### 3. New Subscriber Assignment

A hypothetical subscriber with the following characteristics was assigned to an existing cluster:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: INR 520

The subscriber's features were transformed using the fitted scaler. Euclidean distances to the four cluster centroids were calculated.

| Segment | Distance |
|---|---:|
| New At-Risk Subscribers (3) | 0.152947 |
| Budget Casuals (0) | 1.708266 |
| Steady Mainstream (1) | 2.093665 |
| Premium Power Users (2) | 3.117035 |

The nearest centroid was segment 3, New At-Risk Subscribers. The result was also verified using `kmeans.predict()`.

### 4. Viewing Feature Correlation Analysis

The correlation matrix was calculated for four viewing-related features.

| Feature | Hours Watched | HD Hours | Sports Hours | Channels Watched |
|---|---:|---:|---:|---:|
| Hours Watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD Hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports Hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels Watched | 0.938 | 0.921 | 0.891 | 1.000 |

The following pairs had an absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

These strong correlations indicate overlapping information among some viewing features, which can affect the stability and interpretation of regression coefficients.

### 5. Next-Cycle Recharge Prediction

The target variable was `next_cycle_recharge_inr`. Only subscribers with `churned=0` were included in the spend-prediction training dataset.

Seven input features were used:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

The dataset contained 1,886 eligible subscribers and was split into 1,508 training records and 378 testing records using `test_size=0.2` and `random_state=42`.

The models were built using pipelines with `StandardScaler` and the respective regression estimator.

| Model | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.1567 | 24.7015 |
| Ridge Regression | 0.993 | 20.1564 | 24.7010 |
| Lasso Regression | 0.993 | 20.1135 | 24.6488 |

Ridge and Lasso hyperparameters were tuned using five-fold cross-validation and the R² scoring metric.

| Model | Best Alpha | Best CV R² |
|---|---:|---:|
| Ridge | 0.01 | 0.9941 |
| Lasso | 0.1 | 0.9941 |

### 6. Lasso Feature Selection

The Lasso model produced the following coefficients:

| Feature | Coefficient |
|---|---:|
| monthly_recharge_inr | 269.599989 |
| tenure_months | 0.000000 |
| hours_watched_per_week | -0.000000 |
| hd_hours_per_week | 30.980261 |
| sports_hours_per_week | 23.867188 |
| channels_watched | 0.000000 |
| support_calls_90d | -0.930926 |

The coefficients for `tenure_months`, `hours_watched_per_week` and `channels_watched` were reduced to zero. Lasso performs feature selection through L1 regularisation, which can eliminate less useful or redundant predictors, particularly when features are highly correlated.

### 7. Coefficient Stability Experiment

Five different 80% samples of the training data were created using random states 0 through 4. Linear Regression and Ridge Regression with alpha=30 were fitted on each sample.

The population standard deviation of the standardised coefficient for `hours_watched_per_week` was:

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha=30) | 0.8955 |

Ridge Regression showed lower coefficient variation, indicating greater coefficient stability under changes in the training sample.

### 8. Revenue-at-Risk and Retention Priority

Part B's churn probabilities were combined with predicted next-cycle recharge amounts from the best Ridge pipeline.

Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`

The calculation was performed for all 480 Part B test subscribers, including subscribers who actually churned. The 15 subscribers with the highest estimated revenue at risk were selected.

**Results:**

- Subscribers evaluated: 480
- Priority subscribers selected: 15
- Actual churners among the top 15: 12
- Total estimated revenue at risk: INR 8,716.53

This priority list is built from test-set subscribers whose outcomes are already known. It illustrates the retention-prioritisation method and is not a forward-looking evaluation.

## Part D — Support Copilot

### 1. Reliable LLM Client

Implemented `llm_client.py` with:

- Bearer authorisation and JSON request headers.
- Default offline requests through the supplied `mock_llm.py`.
- Optional live mode controlled by `LLM_MODE=live`, with the API key read from an environment variable.
- Retries only for HTTP 429 responses, with exponential backoff and a maximum of three retries.
- Clear errors for HTTP 400, 401 and 404 responses.
- Detection of responses truncated because `finish_reason` is `length`.

The retry delay schedule uses a base delay of 0.05 seconds and exponential backoff:

| Retry number | Delay |
|---:|---:|
| 0 | 0.05 seconds |
| 1 | 0.10 seconds |
| 2 | 0.20 seconds |

**Client demonstrations:**

- Missing authorisation returned HTTP 401.
- An incorrect endpoint returned HTTP 404.
- A request with `max_tokens=3` returned `finish_reason=length`.
- The model had no memory between independent calls. Including the earlier conversation history allowed it to answer the name question correctly.
- After a reset, 30 logical requests were completed successfully. Exactly 3 requests initially received HTTP 429 responses and were recovered through retries, resulting in 33 total calls to `post`.

### 2. Ticket Classification

Evaluated three classification approaches on 146 readable tickets. Four unreadable tickets were excluded.

| Approach | Valid outputs | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0.00% |
| Zero-shot prompt | 146/146 | 123/146 | 84.25% |
| Few-shot prompt | 146/146 | 142/146 | 97.26% |

The weak prompt failed to produce valid category labels. Few-shot prompting improved accuracy by providing labelled examples to guide classification.

The few-shot classifier made four incorrect predictions:

| Ticket | Actual Category | Few-shot Prediction |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

The zero-shot predictions for these tickets were also reviewed during evaluation.

**Proposed prompt improvements**

The prompt can be improved by adding clearer category definitions and contrasting examples for commonly confused categories, especially `plan_change` versus `billing` and `cancellation` versus `signal`. It should also instruct the model to identify the subscriber's primary intent and distinguish a service problem from an explicit request to cancel or change a plan.

**Chain-of-Thought prompting**

A reasoning step can help the model identify the customer's primary intent, compare it against the category definitions and select the most appropriate label. However, requesting additional reasoning increases token usage and response latency, so it should be evaluated against the accuracy improvement to determine whether the extra cost is justified.

Output: `outputs/ticket_classification.csv`

### 3. Structured Ticket Extraction

Used Pydantic validation to extract structured information from 150 tickets.

- Total tickets: 150
- Valid extracted records: 146
- Valid records on the first attempt: 118
- Records recovered after one retry: 28
- Records requiring manual review: 4
- Refund requests: 31
- Records with null subscriber IDs: 75
- Rate-limit responses recovered: 23

**First-attempt validation failures:**

A total of 32 records failed validation on the first attempt:

| Failure type | Count | Details |
|---|---:|---|
| Invalid JSON | 16 | 12 responses contained chatty prose around JSON; 4 were unreadable |
| Schema validation errors | 16 | 6 had urgency values outside the allowed range; 10 had invalid categories |

Of the 32 initial failures, 28 were recovered after one retry. The remaining four tickets — T0018, T0059, T0104 and T0141 — required manual review.

Invalid or unreadable responses were handled through validation and retry handling rather than allowing the pipeline to crash. Records that could not be validated were marked for manual review.

Output: `outputs/ticket_extractions.jsonl`

### 4. Policy RAG

Built a ChromaDB retrieval pipeline using the five policy documents.

- Chunk size: 400 characters
- Chunk overlap: 60 characters
- Total policy chunks: 13
- Evaluation questions: 16
- Answerable questions: 12
- Unanswerable questions: 4
- Answerable questions with the expected fact in the top three retrieved chunks: 12/12
- Grounded answers containing the expected fact: 12/12
- Unanswerable questions receiving the exact fallback response: 4/4
- Ungrounded answers: all 16 received the same confident invented answer.

**Chunk-size comparison**

| Configuration | Chunks | Expected facts in top 3 | Correct grounded answers |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12/12 | 12/12 |
| 200 / 30 | 25 | 11/12 | 8/12 |

Smaller chunks sometimes separated relevant facts from their surrounding context, making retrieval less reliable. Although they produced more chunks, they did not improve answer accuracy.

**Similarity threshold calibration**

The similarity threshold was calibrated to **0.31884774565696716**.

| Question Type | Minimum Similarity | Maximum Similarity |
|---|---:|---:|
| Answerable | 0.333993 | 0.636555 |
| Unanswerable | -0.046615 | 0.303703 |

The threshold was selected between the highest unanswerable similarity and the lowest answerable similarity. This allowed the retrieval pipeline to distinguish the evaluated answerable questions from the unanswerable questions and return the exact fallback response when policy evidence was insufficient.
**Retrieval evaluation and baseline comparison**

- Top-1 retrieval accuracy: 12/12 answerable questions (100%).
- Top-3 retrieval accuracy: 12/12 answerable questions (100%).
- Keyword-based baseline accuracy: 9/12 answerable questions (75%).
- The vector retrieval approach improved top-3 retrieval accuracy over the keyword baseline by 3 questions.

The closest unanswerable question was *"Is international roaming available on the mobile app?"*, with a similarity score of 0.303703. This was approximately 0.015145 below the calibrated threshold of 0.318848.

The relatively narrow gap highlights the need to test the threshold with additional questions and policy variations before operational use.

Output: `outputs/rag_eval.csv`

### 5. Retention Copilot

Implemented `copilot.py` to combine the outputs of Parts A, B, C and D.

For each of the 15 priority subscribers, the copilot:

1. Retrieves subscriber information and recharge features from SQLite.
2. Rebuilds the subscriber feature row using the shared feature-building function.
3. Loads the saved churn model and checks its prediction against the probability in the priority list to four decimal places.
4. Assigns a risk band using the 0.40 High and 0.20 Medium thresholds.
5. Retrieves the subscriber's segment and the top three relevant policy chunks.
6. Generates a retention brief and validates it with Pydantic and consistency checks.

**Final execution results**

- Priority subscribers processed: 15
- Validated briefs: 15/15
- High risk: 14
- Medium risk: 1
- Low risk: 0

| Recommended Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| No retention offer; continue monitoring | 1 |

All 15 briefs use `retention_offers_policy.txt` as their policy source.

**Retention offer rules**

| Condition | Recommended Action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk, fewer than 3 failed recharges, and tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| High risk, fewer than 3 failed recharges, and tenure below 12 months | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

Output: `outputs/retention_briefs.jsonl`

## Limitations and Next Steps

1. **Synthetic data:** All subscriber, recharge and ticket records are fictional. Model performance and business findings should not be treated as evidence of real Tata Play customer behaviour. The next step would be to validate the pipeline on authorised, representative production data.

2. **Single observation and label window:** Churn prediction uses a snapshot ending 31 March 2026 and an April 2026 churn label. Performance across other months, seasons and changing customer behaviour has not been established. The model should be evaluated on additional time-based holdout periods.

3. **Offline deterministic mock LLM:** The default `mock_llm.py` is a deterministic stand-in, not a real language model. Its behaviour does not establish how a hosted LLM would perform on real customer tickets. A controlled evaluation with an approved hosted model could be considered separately, while retaining the offline implementation for reproducibility.

4. **Test-set-based retention priority list:** The 15-person priority list was generated from the Part B test subscribers, whose actual outcomes are already known. It demonstrates how churn probability and predicted recharge can be combined, but it is not a prospective retention campaign evaluation. A future deployment should generate priorities from a genuinely unseen current subscriber population.

5. **Narrow retrieval-threshold margin:** The highest unanswerable similarity was 0.303703 and the lowest answerable similarity was 0.333993. The separation is relatively small. New policy documents or differently worded questions may change the similarity distribution, so the threshold should be re-evaluated with a larger and more varied policy evaluation set.

6. **Model and policy monitoring:** Subscriber behaviour, recharge patterns and company policies can change. The churn model, spend model, retention rules and retrieval index would need periodic review, updated evaluation data and appropriate human oversight before operational use.

7. **Retention actions require business validation:** The recommended offers are based on the fictional policy documents and the project rules. Real customer offers would require approval against current company policy, eligibility conditions, costs and customer preferences.

The project demonstrates an end-to-end workflow connecting data quality, SQL, churn prediction, segmentation, revenue prioritisation, structured ticket processing, policy retrieval and validated retention recommendations.
