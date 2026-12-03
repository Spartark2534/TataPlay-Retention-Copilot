
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. Load clean subscriber data
# --------------------------------------------------

DATA_PATH = Path("data/clean/subscribers.csv")

subscribers = pd.read_csv(DATA_PATH)

print("Subscriber data shape:", subscribers.shape)

# --------------------------------------------------
# 2. Select clustering features
# --------------------------------------------------

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

X = subscribers[CLUSTER_FEATURES]

# --------------------------------------------------
# 3. Standardise the features
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeatures standardised successfully.")

# --------------------------------------------------
# 4. Evaluate K values from 2 to 8
# --------------------------------------------------

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== K-MEANS EVALUATION ==========")
print(results_df.to_string(index=False))

print("\nK-means evaluation completed.")

# --------------------------------------------------
# 6. Fit final K-Means model with K=4
# --------------------------------------------------

FINAL_K = 4

final_kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = final_kmeans.fit_predict(X_scaled)

# --------------------------------------------------
# 7. Profile each segment
# --------------------------------------------------

segment_profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_weekly_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\n========== FINAL SEGMENT PROFILES ==========")
print(segment_profile.round(3).to_string(index=False))

# --------------------------------------------------
# 8. Identify Premium and At-Risk segments
# --------------------------------------------------

premium_segment = segment_profile.loc[
    segment_profile["avg_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_segment = segment_profile.loc[
    segment_profile["churn_rate"].idxmax(),
    "segment_id"
]

print("\nPremium segment ID:", premium_segment)
print("At-Risk segment ID:", at_risk_segment)

# --------------------------------------------------
# 9. Business names and recommended actions
# --------------------------------------------------

SEGMENT_NAMES = {
    0: "Budget Casuals",
    1: "Steady Mainstream",
    2: "Premium Power Users",
    3: "New At-Risk Subscribers",
}

SEGMENT_ACTIONS = {
    0: "Offer affordable add-ons and personalised viewing recommendations",
    1: "Encourage auto-renewal and suitable plan upgrades",
    2: "Reward loyalty with premium content and package benefits",
    3: "Prioritise onboarding, service checks and targeted retention offers",
}

subscribers["segment_name"] = subscribers["segment_id"].map(SEGMENT_NAMES)

print("\n========== SEGMENT NAMES AND ACTIONS ==========")

for segment_id in range(FINAL_K):
    print(f"\nSegment {segment_id}: {SEGMENT_NAMES[segment_id]}")
    print(f"Recommended action: {SEGMENT_ACTIONS[segment_id]}")


# --------------------------------------------------
# 10. Assign a new subscriber by hand
# --------------------------------------------------

print("\n========== NEW SUBSCRIBER ASSIGNMENT ==========")

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Apply the same scaler fitted on the original subscribers
new_subscriber_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distance to every cluster centroid
distances = np.linalg.norm(
    final_kmeans.cluster_centers_ - new_subscriber_scaled,
    axis=1
)

distance_df = pd.DataFrame({
    "segment_id": range(FINAL_K),
    "segment_name": [SEGMENT_NAMES[i] for i in range(FINAL_K)],
    "distance": distances
}).sort_values("distance")

print("\nDistances to cluster centroids:")
print(distance_df.to_string(index=False))

# Nearest centroid assignment
manual_segment = int(distance_df.iloc[0]["segment_id"])

# Verify using KMeans predict
predicted_segment = int(
    final_kmeans.predict(new_subscriber_scaled)[0]
)

print("\nManual nearest-centroid segment:", manual_segment)
print("KMeans predict segment:", predicted_segment)
print("Assigned segment:", SEGMENT_NAMES[manual_segment])

assert manual_segment == predicted_segment

print("Manual assignment matches KMeans predict.")


# --------------------------------------------------
# 11. Export subscriber segments
# --------------------------------------------------

print("\n========== EXPORT SEGMENTS ==========")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_path = OUTPUT_DIR / "segments.csv"

segments_output.to_csv(segments_path, index=False)

print(f"Segments saved to: {segments_path}")
print("Rows:", len(segments_output))
print("\nSample records:")
print(segments_output.head())

assert len(segments_output) == 2400
assert segments_output["subscriber_id"].is_unique
assert segments_output["segment_name"].notna().all()

print("\nSegment export verification passed.")
