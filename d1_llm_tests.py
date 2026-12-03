
"""Demonstrate the required behaviours of the offline mock LLM client."""

import mock_llm
from llm_client import call_llm


def test_authentication_and_wrong_url():
    """Verify that missing authentication returns 401 and a wrong URL returns 404."""
    mock_llm.reset()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
    }

    no_auth = mock_llm.post(
        mock_llm.URL,
        headers={},
        json=payload,
    )

    wrong_url = mock_llm.post(
        "https://wrong-url.example.com",
        headers={"Authorization": "Bearer test-key"},
        json=payload,
    )

    print("Authentication and URL tests:")
    print("Missing Authorization status:", no_auth.status_code)
    print("Wrong URL status:", wrong_url.status_code)

    assert no_auth.status_code == 401
    assert wrong_url.status_code == 404


def test_token_limit():
    """Verify that a three-token limit produces a length finish reason."""
    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={"Authorization": "Bearer test-key"},
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "What is my name?"}
            ],
            "max_tokens": 3,
        },
    )

    finish_reason = response.json()["choices"][0]["finish_reason"]

    print("\nToken-limit test:")
    print("Finish reason:", finish_reason)

    assert response.status_code == 200
    assert finish_reason == "length"


def test_conversation_memory():
    """Verify that the mock uses conversation history only when it is provided."""
    mock_llm.reset()

    no_history = call_llm(
        [{"role": "user", "content": "What is my name?"}]
    )

    mock_llm.reset()

    with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )

    print("\nConversation-memory test:")
    print("Without history:", no_history)
    print("With history:", with_history)

    assert no_history == "I do not know your name."
    assert with_history == "Your name is Asha."


def test_rate_limit_recovery():
    """Verify that 30 successful logical requests recover from three rate limits."""
    mock_llm.reset()

    messages = [
        {"role": "user", "content": "Hello"}
    ]

    successful_calls = 0

    for _ in range(30):
        result = call_llm(messages)

        if result:
            successful_calls += 1

    total_post_calls = mock_llm._state["calls"]
    recovered_rate_limits = total_post_calls - successful_calls

    print("\nRate-limit recovery test:")
    print("Successful logical requests:", successful_calls)
    print("Total calls to mock post:", total_post_calls)
    print("Recovered rate limits:", recovered_rate_limits)

    assert successful_calls == 30
    assert total_post_calls == 33
    assert recovered_rate_limits == 3


def main():
    """Run all required LLM client demonstrations."""
    test_authentication_and_wrong_url()
    test_token_limit()
    test_conversation_memory()
    test_rate_limit_recovery()

    print("\nAll LLM client demonstrations passed.")


if __name__ == "__main__":
    main()
