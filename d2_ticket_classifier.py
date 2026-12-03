
"""Run weak, zero-shot and few-shot ticket classification experiments."""

from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}


def convert_messages(prompt_value):
    """Convert LangChain messages into the dictionary format expected by mock_llm."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content,
        })

    return call_llm(messages)


def build_prompts(examples):
    """Build the weak, zero-shot and few-shot classification prompts."""
    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "{ticket}"),
    ])

    strong_system = """
TICKET CLASSIFIER

You are an experienced customer support ticket classifier.

Your task is to classify the customer's ticket into exactly one
of the following four categories:

- billing
- signal
- plan_change
- cancellation

Respond with only the label.
Do not explain your answer.
Do not create or use any labels outside the four allowed categories.
""".strip()

    zero_shot_prompt = ChatPromptTemplate.from_messages([
        ("system", strong_system),
        ("human", "{ticket}"),
    ])

    example_text = "\n\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

    few_shot_system = (
        strong_system
        + "\n\nHere are labelled examples:\n\n"
        + example_text
        + "\n\nUse these examples to classify the next ticket."
    )

    few_shot_prompt = ChatPromptTemplate.from_messages([
        ("system", few_shot_system),
        ("human", "{ticket}"),
    ])

    return {
        "weak": weak_prompt,
        "zero_shot": zero_shot_prompt,
        "few_shot": few_shot_prompt,
    }


def run_experiment(prompt, tickets):
    """Run one classification prompt and count recovered rate-limit responses."""
    original_post = mock_llm.post
    rate_limit_count = {"count": 0}

    def tracked_post(*args, **kwargs):
        """Track HTTP 429 responses while preserving the original mock behaviour."""
        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            rate_limit_count["count"] += 1

        return response

    mock_llm.reset()
    mock_llm.post = tracked_post

    try:
        chain = prompt | convert_messages | StrOutputParser()

        predictions = [
            chain.invoke({"ticket": ticket})
            for ticket in tickets
        ]

    finally:
        mock_llm.post = original_post

    return predictions, rate_limit_count["count"]


def evaluate_predictions(predictions, actual):
    """Calculate valid-label count, correct predictions and accuracy."""
    valid_count = sum(
        prediction.strip().lower() in VALID_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction.strip().lower() == truth
        for prediction, truth in zip(predictions, actual)
    )

    accuracy = correct_count / len(actual) * 100

    return valid_count, correct_count, accuracy


def main():
    """Run all three classification experiments and save their results."""
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")

    # Remove unreadable tickets containing only "..."
    tickets["text"] = tickets["text"].fillna("").astype(str)
    tickets = tickets[
        tickets["text"].str.strip() != "..."
    ].copy()

    tickets = tickets.reset_index(drop=True)

    print("Ticket classification dataset")
    print("Readable tickets:", len(tickets))
    print("Few-shot examples:", len(examples))

    assert len(tickets) == 146, "Expected exactly 146 readable tickets."
    assert len(examples) == 13, "Expected exactly 13 few-shot examples."

    prompts = build_prompts(examples)

    ticket_texts = tickets["text"].tolist()
    actual = tickets["true_category"].tolist()

    results = {}

    for prompt_name, prompt in prompts.items():
        predictions, recovered_limits = run_experiment(
            prompt,
            ticket_texts,
        )

        valid, correct, accuracy = evaluate_predictions(
            predictions,
            actual,
        )

        results[prompt_name] = predictions

        print(f"\n{prompt_name.upper()} RESULTS")
        print(f"Valid labels: {valid}/146")
        print(f"Correct predictions: {correct}/146")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Recovered rate limits: {recovered_limits}")

    # Save the required zero-shot and few-shot predictions.
    output = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "true_category": tickets["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })

    output_path = OUTPUT_DIR / "ticket_classification.csv"
    output.to_csv(output_path, index=False)

    print("\nSaved:", output_path)

    # Display the four few-shot classification errors.
    few_shot_normalized = (
        output["few_shot"].str.strip().str.lower()
    )

    errors = output[
        few_shot_normalized != output["true_category"].str.lower()
    ]

    print("\nFEW-SHOT CLASSIFICATION ERRORS")
    print("Number of errors:", len(errors))
    print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
