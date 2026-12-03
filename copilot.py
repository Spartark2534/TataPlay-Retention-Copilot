
"""Generate validated retention briefs for high-priority Tata Play subscribers."""

from chromadb.api.models import AsyncCollection
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

import mock_llm
from features import build_subscriber_features, FEATURE_COLUMNS
from d4_policy_rag import build_vector_store, retrieve
from llm_client import call_llm


DATABASE_PATH = Path("data/tataplay.db")
PRIORITY_PATH = Path("outputs/retention_priority.csv")
SEGMENTS_PATH = Path("outputs/segments.csv")
MODEL_PATH = Path("outputs/churn_model.joblib")
OUTPUT_PATH = Path("outputs/retention_briefs.jsonl")

SNAPSHOT_DATE = "2026-03-31"
WINDOW_START = "2025-09-30"


class RetentionBrief(BaseModel):
    """Validated retention recommendation generated for one subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_risk_band(probability):
    """Assign a risk band using the project probability thresholds."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def get_expected_action(risk_band, tenure_months, failed_recharges):
    """Determine the expected action using the project's retention rules."""
    if risk_band == "High" and failed_recharges >= 3:
        return "auto-renew setup call and grace extension"

    if risk_band == "High" and tenure_months >= 12:
        return "15% loyalty discount"

    if risk_band == "High":
        return "free add-on pack for 2 months"

    return "no offer"


def load_database_data():
    """Load subscriber and recharge records from the SQLite database."""
    connection = sqlite3.connect(DATABASE_PATH)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection,
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges",
            connection,
        )

    finally:
        connection.close()

    return subscribers, recharges


def get_subscriber_sql_facts(subscriber_id):
    """Read subscriber tenure and six-month failed recharge count using SQL."""
    connection = sqlite3.connect(DATABASE_PATH)

    query = """
        SELECT
            s.tenure_months,
            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed'
                         AND date(r.recharge_date)
                             BETWEEN date(?) AND date(?)
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    try:
        result = connection.execute(
            query,
            (WINDOW_START, SNAPSHOT_DATE, subscriber_id),
        ).fetchone()

    finally:
        connection.close()

    if result is None:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    tenure_months, failed_recharges = result

    return int(tenure_months), int(failed_recharges)


def build_feature_lookup():
    """Build the shared Part B feature table for all subscribers."""
    subscribers, recharges = load_database_data()

    feature_table = build_subscriber_features(
        subscribers,
        recharges,
        snapshot_date=SNAPSHOT_DATE,
    )

    return feature_table.set_index("subscriber_id")




def build_policy_context(collection, subscriber_id, risk_band,
                         tenure_months, failed_recharges):
    """Retrieve top policy chunks and reconstruct adjacent overlapping chunks."""

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    chunks = retrieve(
        collection,
        query,
        k=3,
    )
    # Group retrieved chunks by their source file.
    grouped = {}

    for chunk in chunks:
        source = chunk["source"]
        grouped.setdefault(source, []).append(chunk)

    context_parts = []

    for source, source_chunks in grouped.items():
        # Restore original document order.
        source_chunks.sort(key=lambda item: item["chunk"])

        merged_text = source_chunks[0]["text"]

        for next_chunk in source_chunks[1:]:
            next_text = next_chunk["text"]

            # Find the largest overlap between the previous text
            # and the next chunk, up to 60 characters.
            overlap = min(60, len(merged_text), len(next_text))

            while overlap > 0:
                if merged_text.endswith(next_text[:overlap]):
                    break
                overlap -= 1

            merged_text += next_text[overlap:]

        context_parts.append(
            f"[{source}]\n{merged_text}"
        )

    context = "\n\n".join(context_parts)

    return context, chunks


def build_messages(facts, policy_context):
    """Build the exact retention brief prompt structure."""
    system_message = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Generate a retention brief as a JSON object only.
Use the supplied subscriber facts and policy context.
Do not invent subscriber information or policy rules.
The JSON must contain:
subscriber_id, risk_band, recommended_action, policy_source.
""".strip()

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {facts['tenure_months']}\n"
        f"failed_recharges_6m: {facts['failed_recharges_6m']}\n"
        f"segment: {facts['segment']}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]



def validate_brief(response, facts, expected_action):
    """Parse the model response and check subscriber, risk, source and action consistency."""
    brief = RetentionBrief.model_validate_json(response)

    if brief.subscriber_id != facts["subscriber_id"]:
        raise ValueError("Subscriber ID does not match the input facts.")

    if brief.risk_band != facts["risk_band"]:
        raise ValueError("Risk band does not match the calculated risk band.")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Unexpected policy source.")

    action = brief.recommended_action.casefold()

    action_keywords = {
        "auto-renew setup call and grace extension": [
            "auto-renew",
            "grace",
        ],
        "15% loyalty discount": [
            "discount",
            "15%",
        ],
        "free add-on pack for 2 months": [
            "free",
            "add-on",
            "2 months",
        ],
        "no offer": [
            "no offer",
        ],
    }

    required_keywords = action_keywords[expected_action]

    if expected_action == "15% loyalty discount":
        valid_action = (
        "discount" in action
        and ("15%" in action or "15 percent" in action)
    )

    elif expected_action == "no offer":
        valid_action = (
        "no offer" in action
        or "no retention offer" in action
    )

    else:
        valid_action = all(
        keyword in action for keyword in required_keywords
    )

    if not valid_action:
        raise ValueError(
            f"Recommended action does not follow the rule: {expected_action}"
        )

    return brief


def generate_validated_brief(facts, policy_context):
    """Generate a retention brief and retry while preserving the original facts."""
    messages = build_messages(facts, policy_context)

    expected_action = get_expected_action(
        facts["risk_band"],
        facts["tenure_months"],
        facts["failed_recharges_6m"],
    )

    last_error = None

    for attempt in range(3):
        response = call_llm(messages)

        try:
            brief = validate_brief(
                response,
                facts,
                expected_action,
            )

            return brief, attempt + 1

        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            last_error = error

            # Preserve the original FACTS and POLICY CONTEXT in the last user message.
            # The mock reads the last user message on every retry.
            messages[-1]["content"] += (
                "\n\nVALIDATION ERROR: "
                f"{error}. Correct the JSON and return only the JSON object."
            )

            # Do not append a separate user message containing only the error.

    raise ValueError(
        f"Could not validate brief for {facts['subscriber_id']} "
        f"after three attempts. Last error: {last_error}"
    )



def build_brief(subscriber_id, priority_row, feature_lookup,
                segment_lookup, model, collection):
    """Build one subscriber's facts, verify the churn score and generate a retention brief."""

    # Read tenure and failed recharge count directly from SQLite.
    tenure_months, failed_recharges = get_subscriber_sql_facts(
        subscriber_id
    )

    # Retrieve the complete shared feature row.
    feature_row = feature_lookup.loc[[subscriber_id]].copy()

    # Convert pandas missing values to NumPy NaN for the saved pipeline.
    feature_row = feature_row.replace({None: np.nan})

    model_input = feature_row[FEATURE_COLUMNS]

    # Re-score using the saved Part B pipeline.
    probabilities = model.predict_proba(model_input)[0]
    positive_index = list(model.classes_).index(1)
    calculated_probability = float(probabilities[positive_index])

    saved_probability = float(
        priority_row["churn_probability"]
    )

    assert round(calculated_probability, 4) == round(
        saved_probability, 4
    ), (
        f"Churn probability mismatch for {subscriber_id}: "
        f"calculated={calculated_probability:.6f}, "
        f"saved={saved_probability:.6f}"
    )

    risk_band = get_risk_band(saved_probability)
    segment = segment_lookup[subscriber_id]

    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment": segment,
    }

    policy_context, chunks = build_policy_context(
        collection,
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
    )

    brief, attempts = generate_validated_brief(
        facts,
        policy_context,
    )

    output_record = {
        "subscriber_id": subscriber_id,
        "facts": facts,
        "churn_probability": saved_probability,
        "predicted_next_recharge_inr": float(
            priority_row["predicted_next_recharge_inr"]
        ),
        "revenue_at_risk_inr": float(
            priority_row["revenue_at_risk_inr"]
        ),
        "brief": brief.model_dump(),
        "validation_attempts": attempts,
    }

    return output_record



def main():
    """Generate and save validated retention briefs for all 15 priority subscribers."""
    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    model = joblib.load(MODEL_PATH)

    feature_lookup = build_feature_lookup()

    segment_lookup = segments.set_index(
        "subscriber_id"
    )["segment_name"].to_dict()

    # Build the policy vector store using the same 400/60 configuration.
    client, collection, chunk_count = build_vector_store(
        size=400,
        overlap=60,
    )

    print("Priority subscribers:", len(priority))
    print("Policy chunks:", chunk_count)

    mock_llm.reset()

    records = []

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:

        for _, priority_row in priority.iterrows():
            subscriber_id = priority_row["subscriber_id"]

            record = build_brief(
                subscriber_id,
                priority_row,
                feature_lookup,
                segment_lookup,
                model,
                collection,
            )

            output_file.write(
                json.dumps(record) + "\n"
            )

            records.append(record)

            print(
                f"Validated {subscriber_id}: "
                f"{record['brief']['risk_band']} risk, "
                f"{record['brief']['recommended_action']}"
            )

    results = pd.DataFrame(records)

    briefs = pd.DataFrame([
        record["brief"]
        for record in records
    ])

    print("\nRETENTION COPILOT RESULTS")
    print("Total briefs:", len(records))
    print("Validated briefs:", len(briefs))

    print("\nRisk band counts:")
    print(briefs["risk_band"].value_counts().to_string())

    print("\nDistinct recommended actions:")
    print(briefs["recommended_action"].value_counts().to_string())

    print("\nPolicy source counts:")
    print(briefs["policy_source"].value_counts().to_string())

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
