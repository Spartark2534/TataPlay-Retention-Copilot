"""a2_clean.py -- Part A, tasks 3 and 4: clean subscribers and recharges.
Reads data/raw, writes data/clean. Missing values are NOT filled here: imputation belongs inside the Part B pipeline."""
import os
import shutil

import numpy as np
import pandas as pd

RAW, CLEAN = "data/raw", "data/clean"
os.makedirs(CLEAN, exist_ok=True)
failures = []


def check(label, got, expected):
    """Print PASS or MISMATCH for one figure compared with the brief's reference value."""
    ok = got == expected
    print(f"[{'PASS' if ok else 'MISMATCH'}] {label}: got {got}, expected {expected}")
    if not ok:
        failures.append(label)


# ---------------------------------------------------------------- subscribers
subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
subs = subs_raw.drop_duplicates().reset_index(drop=True)   # first occurrence kept, file order kept
n_sub_dups = len(subs_raw) - len(subs)

CITY_MAP = {"chennai": "Chennai", "madras": "Chennai",
            "mumbai": "Mumbai", "bombay": "Mumbai",
            "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
            "delhi": "Delhi", "new delhi": "Delhi",
            "hyderabad": "Hyderabad", "hyd": "Hyderabad",
            "pune": "Pune",
            "kolkata": "Kolkata", "calcutta": "Kolkata"}
city_clean = subs["city"].str.strip().str.lower().map(CITY_MAP)
assert city_clean.notna().all(), "a city spelling is missing from CITY_MAP"
n_city_changed = int((city_clean != subs["city"]).sum())
subs["city"] = city_clean

AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
auto_clean = subs["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
assert auto_clean.notna().all(), "an auto_renew spelling is missing from AUTO_MAP"
n_auto_changed = int((auto_clean != subs["auto_renew"]).sum())
subs["auto_renew"] = auto_clean

bad_age = subs["age"].notna() & ~subs["age"].between(10, 100)
n_bad_age = int(bad_age.sum())
subs.loc[bad_age, "age"] = np.nan
subs["age"] = subs["age"].astype("Int64")                   # whole numbers, blanks stay blank

print("---- subscribers ----")
check("rows after removing duplicates", len(subs), 2400)
check("exact duplicate rows removed", n_sub_dups, 15)
check("distinct cities", subs["city"].nunique(), 7)
check("city counts", subs["city"].value_counts().to_dict(),
      {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
check("auto_renew counts", subs["auto_renew"].value_counts().to_dict(), {"No": 1355, "Yes": 1045})
check("missing age (blank + impossible)", int(subs["age"].isna().sum()), 104)
check("missing payment_mode", int(subs["payment_mode"].isna().sum()), 114)
check("churned subscribers", int(subs["churned"].sum()), 514)
check("churn rate %", round(100 * subs["churned"].mean(), 2), 21.42)
check("blank next_cycle_recharge_inr (equals churners)", int(subs["next_cycle_recharge_inr"].isna().sum()), 514)

subs.to_csv(f"{CLEAN}/subscribers.csv", index=False)

# ---------------------------------------------------------------- recharges
rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
rech = rech_raw.drop_duplicates().reset_index(drop=True)
n_rech_dups = len(rech_raw) - len(rech)

orphan = ~rech["subscriber_id"].isin(subs["subscriber_id"])
n_orphans = int(orphan.sum())
rech = rech.loc[~orphan].reset_index(drop=True)

status_clean = rech["status"].str.strip().str.lower()
n_status_changed = int((status_clean != rech["status"]).sum())
rech["status"] = status_clean

amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
bad_amount = amount_num.isna()
n_amount_rebuilt = int(bad_amount.sum())
monthly = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
rech["amount_inr"] = amount_num.where(~bad_amount, monthly).astype("int64")

rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d")

print("\n---- recharges ----")
check("exact duplicate rows removed", n_rech_dups, 60)
check("orphan rows removed", n_orphans, 10)
check("rows after cleaning", len(rech), 12985)
check("amounts rebuilt", n_amount_rebuilt, 364)
check("status counts", rech["status"].value_counts().to_dict(), {"success": 11442, "failed": 1422, "pending": 121})
check("total successful amount (INR)", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()), 6457573)

out = rech.copy()
out["recharge_date"] = out["recharge_date"].dt.strftime("%Y-%m-%d")
out.to_csv(f"{CLEAN}/recharges.csv", index=False)

# ---------------------------------------------------------------- plans
shutil.copyfile(f"{RAW}/plans.csv", f"{CLEAN}/plans.csv")

# ---------------------------------------------------------------- rule log for the README
print("\n---- RULE LOG (copy into the README) ----")
print(f"S1  duplicate subscriber rows removed      : {n_sub_dups}")
print(f"S2  city values changed                    : {n_city_changed}")
print(f"S3  auto_renew values changed              : {n_auto_changed}")
print(f"S4  impossible ages set to missing         : {n_bad_age}")
print(f"S5  duplicate recharge rows removed        : {n_rech_dups}")
print(f"S6  orphan recharge rows removed           : {n_orphans}")
print(f"S7  status values lower-cased              : {n_status_changed}")
print(f"S8  amounts rebuilt from monthly recharge  : {n_amount_rebuilt}")
print(f"S9  dates parsed                           : {len(rech)}")
print("S10 plans.csv copied unchanged")

if failures:
    print("\nMISMATCHES:", failures)
    raise SystemExit(1)
print("\nAll checks passed. Clean files written to data/clean/.")