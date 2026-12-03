
"""Validate and extract structured information from all support tickets."""

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from llm_client import call_llm


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    """Validated structure containing the important information from a ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def convert_messages(prompt_value):
    """Convert LangChain messages and send them through the LLM client."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content,
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(messages)


def demonstrate_pydantic_validation(parser):
    """Demonstrate Pydantic type conversion and validation errors."""
    print("\nPYDANTIC VALIDATION DEMONSTRATIONS")

    valid_input = {
        "subscriber_id": "TP00123",
        "category": "billing",
        "urgency": "3",
        "wants_refund": True,
    }

    valid_record = TicketRecord.model_validate(valid_input)

    print("\nValid input with string urgency:")
    print(valid_record)
    print("Urgency type:", type(valid_record.urgency).__name__)

    invalid_urgency = {
        "subscriber_id": "TP00123",
        "category": "billing",
        "urgency": 9,
        "wants_refund": True,
    }

    invalid_category = {
        "subscriber_id": "TP00123",
        "category": "refund",
        "urgency": 3,
        "wants_refund": True,
    }

    for description, data in [
        ("Invalid urgency", invalid_urgency),
        ("Invalid category", invalid_category),
    ]:
        try:
            TicketRecord.model_validate(data)

        except ValidationError as error:
            print(f"\n{description}:")

            for item in error.errors():
                print(
                    "Field:",
                    item["loc"][0],
                    "| Error type:",
                    item["type"],
                )


def classify_first_attempt_failure(reply):
    """Identify whether a failed first response contains invalid JSON or schema data."""
    try:
        json.loads(reply)
        return "valid_json_schema_error"

    except (json.JSONDecodeError, TypeError):
        return "invalid_json"


def build_extraction_prompt(parser):
    """Build the extraction prompt with Pydantic format instructions."""
    system_message = """
TICKET EXTRACTOR

You are a customer support ticket information extraction assistant.

Extract the subscriber ID, category, urgency and refund preference
from the ticket.

Follow the output schema exactly.
Return a valid JSON object and do not add explanations.
Use only the permitted category values.
""".strip()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message + "\n\n{format_instructions}"),
        ("human", "{ticket}"),
    ])

    return prompt.partial(
        format_instructions=parser.get_format_instructions()
    )



def run_extraction(ticket, prompt, parser):
    """Extract one ticket, retry validation failures twice and return its outcome."""
    formatted_prompt = prompt.format_prompt(ticket=ticket)
    prompt_messages = formatted_prompt.to_messages()

    chain = prompt | convert_messages | parser

    attempts = 0
    first_failure_type = None

    try:
        attempts += 1
        record = chain.invoke({"ticket": ticket})

        return {
            "status": "valid_first_attempt",
            "attempts": attempts,
            "record": record,
            "first_failure_type": None,
        }

    except Exception as first_error:
        current_error = first_error
        bad_reply = getattr(first_error, "llm_output", None)

        if bad_reply is None:
            bad_reply = str(first_error)

        first_failure_type = classify_first_attempt_failure(bad_reply)

        messages = [
            {
                "role": (
                    "system" if message.type == "system"
                    else "user" if message.type == "human"
                    else "assistant"
                ),
                "content": message.content,
            }
            for message in prompt_messages
        ]

        # Retry up to two times after the first attempt.
        for retry_number in range(2):
            attempts += 1

            # Append the previous invalid response and its validation error.
            messages.append({
                "role": "assistant",
                "content": bad_reply,
            })

            messages.append({
                "role": "user",
                "content": "VALIDATION ERROR: " + str(current_error),
            })

            corrected_reply = None

            try:
                corrected_reply = call_llm(messages)
                record = parser.parse(corrected_reply)

                return {
                    "status": "valid_after_retry",
                    "attempts": attempts,
                    "record": record,
                    "first_failure_type": first_failure_type,
                }

            except Exception as retry_error:
                current_error = retry_error

                # Keep the latest model reply for the next retry.
                bad_reply = getattr(retry_error, "llm_output", None)

                if bad_reply is None:
                    bad_reply = (
                        corrected_reply
                        if corrected_reply is not None
                        else str(retry_error)
                    )

        # Do not crash the complete run if both retries fail.
        return {
            "status": "manual_review",
            "attempts": attempts,
            "record": None,
            "first_failure_type": first_failure_type,
        }


def main():
    """Run extraction for all tickets and save validated records as JSONL."""
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    demonstrate_pydantic_validation(parser)

    prompt = build_extraction_prompt(parser)

    original_post = mock_llm.post
    rate_limits = {"count": 0}

    def tracked_post(*args, **kwargs):
        """Count rate-limited mock responses while preserving the original function."""
        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            rate_limits["count"] += 1

        return response

    mock_llm.reset()
    mock_llm.post = tracked_post

    outcomes = []
    first_failure_types = {
        "invalid_json": 0,
        "valid_json_schema_error": 0,
    }

    try:
        with OUTPUT_FILE.open("w", encoding="utf-8") as output_file:

            for _, ticket_row in tickets.iterrows():
                ticket_id = ticket_row["ticket_id"]
                ticket_text = str(ticket_row["text"])

                result = run_extraction(
                    ticket_text,
                    prompt,
                    parser,
                )

                if result["first_failure_type"]:
                    first_failure_types[
                        result["first_failure_type"]
                    ] += 1

                record_data = None

                if result["record"] is not None:
                    record_data = json.loads(
                        result["record"].model_dump_json()
                    )

                output_row = {
                    "ticket_id": ticket_id,
                    "status": result["status"],
                    "attempts": result["attempts"],
                    "record": record_data,
                }

                output_file.write(
                    json.dumps(output_row) + "\n"
                )

                outcomes.append(output_row)

    finally:
        mock_llm.post = original_post

    results = pd.DataFrame(outcomes)

    print("\nTICKET EXTRACTION RESULTS")
    print("Total tickets:", len(results))

    print("\nOutcome counts:")
    print(results["status"].value_counts().to_string())

    print("\nFirst-attempt failure types:")
    print(first_failure_types)

    print("\nRecovered rate-limit responses:", rate_limits["count"])

    valid_records = results[
        results["status"] != "manual_review"
    ]["record"].dropna()

    refund_count = sum(
        record["wants_refund"]
        for record in valid_records
    )

    missing_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    print("\nValid extracted records:", len(valid_records))
    print("Records requesting refunds:", refund_count)
    print("Records with null subscriber ID:", missing_subscriber_count)

    print("\nManual-review tickets:")
    print(
        results[results["status"] == "manual_review"][
            "ticket_id"
        ].tolist()
    )

    print("\nSaved extraction results:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
