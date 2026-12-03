# Tata Play Subscriber Retention & Support Copilot

## Overview

A capstone project built on synthetic, fictional data. It turns messy subscriber and recharge exports into a trusted database (Part A), predicts churn (Part B), segments subscribers and ranks revenue at risk (Part C), and adds a language-model support copilot with policy retrieval and retention briefs (Part D). All monetary values are in INR.

Environment: Python 3.12.10 on Windows. Library versions: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0.

## Reproduce

1. `python -m venv .venv`
2. Activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows)
3. `pip install -r requirements.txt`
4. `python generate_data.py`

## Part A

### Task 2: Raw Data Audit

The raw subscribers dataset contained 2,415 rows and 17 columns, including 15 exact duplicate rows and 2,400 distinct subscriber IDs.

Key subscriber findings:
- Missing age values: 99
- Ages outside the valid 10–100 range: 6
- Missing payment modes: 116
- Distinct raw city spellings: 22
- Distinct raw auto-renew values: 6
- Missing next-cycle recharge values: 516

The raw recharges dataset contained 13,055 rows and 6 columns.

Key recharge findings:
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Nonnumeric recharge amounts: 366
- Distinct raw status spellings: 6
- Orphan recharge rows: 10

The audit was read-only and did not modify either raw dataset.

### Task 3: Data Cleaning

Subscribers:
- Removed 15 exact duplicate rows, leaving 2,400 subscribers.
- Standardized city names into seven cities.
- Standardized auto-renew values into Yes and No.
- Converted six impossible ages into missing values.
- Retained 104 missing age values and 114 missing payment modes.
- Retained the leakage columns `closure_request_logged` and `next_cycle_recharge_inr` in the cleaned dataset.
- Identified 514 churned subscribers, representing a churn rate of 21.42%.

Cleaned city counts:
- Mumbai: 524
- Delhi: 436
- Chennai: 391
- Bengaluru: 386
- Hyderabad: 262
- Pune: 245
- Kolkata: 156

Auto-renew counts:
- No: 1,355
- Yes: 1,045

Recharges:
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

The raw dataset had 366 nonnumeric amounts. Two affected rows were removed as duplicates or orphans before reconstruction, leaving 364 amounts to rebuild.

No missing values were filled during Part A. Impossible ages were converted to missing values. Imputation is performed only in Part B, inside the preprocessing pipeline fitted on training data, preventing information from validation and test data from influencing imputation.

### Task 5: SQLite Database and SQL Queries

Created `data/tataplay.db` containing three tables:
- subscribers: 2,400 rows
- recharges: 12,985 rows
- plans: 6 rows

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

Identified 76 subscribers with no successful recharge. Of these, 68 had zero tenure. A LEFT JOIN with a NULL check was used to retain subscribers without matching successful recharge records. An INNER JOIN would exclude these subscribers.

**Q3: Ranking subscribers within each city**

Used RANK(), DENSE_RANK(), and ROW_NUMBER() to demonstrate ranking behavior and ties.

Number of subscribers with RANK() = 1:
- Bengaluru: 10
- Chennai: 10
- Delhi: 5
- Hyderabad: 5
- Kolkata: 2
- Mumbai: 6
- Pune: 4

ROW_NUMBER() = 1 returned exactly one subscriber per city.

For Kolkata, the first four rows were:
- TP00074: 6,876 (RANK 1, DENSE_RANK 1, ROW_NUMBER 1)
- TP00917: 6,876 (RANK 1, DENSE_RANK 1, ROW_NUMBER 2)
- TP00143: 6,582 (RANK 3, DENSE_RANK 2, ROW_NUMBER 3)
- TP01355: 6,582 (RANK 3, DENSE_RANK 2, ROW_NUMBER 4)

ROW_NUMBER() provides exactly one top-ranked subscriber when a deterministic tie-breaker is used.

**Q4: Running recharge total**

Calculated the running successful recharge total for subscriber TP00010 using SUM() OVER (ORDER BY recharge_date, recharge_id).

The subscriber had five successful recharge rows, with a final running total of INR 2,490.

## Part B

(to be completed)

## Part C

(to be completed)

## Part D

(to be completed)

## Limitations and Next Steps

(to be completed)