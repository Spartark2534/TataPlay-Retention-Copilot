"""a1_audit.py -- READ-ONLY audit of the raw subscribers and recharges tables (Part A, task 2). Writes nothing."""
import pandas as pd

RAW = "data/raw"
subs = pd.read_csv(f"{RAW}/subscribers.csv")
rech = pd.read_csv(f"{RAW}/recharges.csv")


def profile(name, df):
    """Print shape, dtype, missing count and missing percentage of every column."""
    print(f"\n=== {name}: shape={df.shape} ===")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str),
                        "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())


profile("subscribers (raw)", subs)
profile("recharges (raw)", rech)

print("\n=== SUBSCRIBERS: key figures (raw, before any cleaning) ===")
print("rows                          :", len(subs))
print("exact duplicate rows          :", subs.duplicated().sum())
print("distinct subscriber_id        :", subs["subscriber_id"].nunique())
print("blank age                     :", subs["age"].isna().sum())
print("age outside 10-100            :", (subs["age"].notna() & ~subs["age"].between(10, 100)).sum())
print("blank payment_mode            :", subs["payment_mode"].isna().sum())
print("distinct raw city spellings   :", subs["city"].nunique())
print("distinct raw auto_renew values:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr :", subs["next_cycle_recharge_inr"].isna().sum())

print("\n=== RECHARGES: key figures (raw, before any cleaning) ===")
amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
print("rows                          :", len(rech))
print("exact duplicate rows          :", rech.duplicated().sum())
print("distinct recharge_id          :", rech["recharge_id"].nunique())
print("amount_inr not plain numbers  :", amt.isna().sum())
print("distinct raw status spellings :", rech["status"].nunique())
print("orphan rows (no such subscriber):", (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())
print("\nAudit complete. Nothing was modified.")