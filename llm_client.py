
"""Reliable client for the offline mock LLM and optional live API."""

import os
import time
import warnings

import requests
import mock_llm


BASE_DELAY = 0.05
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the mock or optional live LLM.

    Retry only HTTP 429 responses, with at most three retries.
    Return the assistant response text when the request succeeds.
    """
    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not set."
            )

        post_function = requests.post
        url = LIVE_URL
    else:
        post_function = mock_llm.post
        url = mock_llm.URL
        api_key = "offline-mock-key"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    retries = 0

    while True:
        response = post_function(
            url,
            headers=headers,
            json=payload,
        )

        if response.status_code == 200:
            result = response.json()

            if result["choices"][0].get("finish_reason") == "length":
                warnings.warn(
                    "The LLM response was cut short because it reached "
                    "the maximum token limit.",
                    RuntimeWarning,
                )

            return result["choices"][0]["message"]["content"]

        if response.status_code == 429 and retries < 3:
            delay = BASE_DELAY * (2 ** retries)
            time.sleep(delay)
            retries += 1
            continue

        raise RuntimeError(
            f"LLM request failed with status {response.status_code}: "
            f"{response.text}"
        )
