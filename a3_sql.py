"""a3_sql.py -- Part A, task 5: load the clean tables into SQLite and run the four queries in sql/queries.sql."""
import os
import sqlite3

import pandas as pd

CLEAN, DB, QUERIES = "data/clean", "data/tataplay.db", "sql/queries.sql"
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

# ---- 1. write the three clean tables
if os.path.exists(DB):
    os.remove(DB)
con = sqlite3.connect(DB)
tables = {}
for name in ["subscribers", "recharges", "plans"]:
    tables[name] = pd.read_csv(f"{CLEAN}/{name}.csv")
    tables[name].to_sql(name, con, index=False)
    print(f"table {name}: {len(tables[name])} rows")

# ---- 2. run the four queries from the SQL file
with open(QUERIES, encoding="utf-8") as f:
    statements = [s.strip() for s in f.read().split(";") if s.strip()]
assert len(statements) == 4, f"expected 4 statements, found {len(statements)}"
q1, q2, q3, q4 = [pd.read_sql_query(s, con) for s in statements]

# ---- Q1
print("\nQ1 revenue by plan")
print(q1.to_string(index=False))
subs, rech, plans = tables["subscribers"], tables["recharges"], tables["plans"]
m = (rech[rech["status"] == "success"]
     .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
     .merge(plans[["plan_id", "plan_name"]], on="plan_id"))
g = m.groupby("plan_name")["amount_inr"].agg(["sum", "mean"]).round(2)
g["subscribers"] = m.groupby("plan_name")["subscriber_id"].nunique()
print("\nQ1 pandas groupby check, Premium row:")
print(g.loc["Premium"].to_string())

# ---- Q2
print(f"\nQ2: {len(q2)} subscribers never recharged successfully; "
      f"tenure_months == 0 for {int((q2['tenure_months'] == 0).sum())}")

# ---- Q3
print("\nQ3 subscribers with RANK() = 1, per city:")
print(q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("\nQ3 subscribers with ROW_NUMBER() = 1, per city:")
print(q3[q3["row_num"] == 1].groupby("city").size().to_string())
print("\nQ3 Kolkata, first four rows:")
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

# ---- Q4
print("\nQ4 running total for TP00010:")
print(q4.to_string(index=False))
print("rows:", len(q4), "| final running total:", int(q4["running_total_inr"].iloc[-1]))

con.close()