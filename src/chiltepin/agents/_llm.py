# SPDX-License-Identifier: Apache-2.0
"""Asking an LLM for a structured answer, for chiltepin's agents.

instructor makes the model answer with a tool call whose arguments are a
pydantic model, and sends an invalid answer back to the model with what is
wrong. litellm reaches the model's provider, which reads its credentials from
the environment, for example ``AWS_BEARER_TOKEN_BEDROCK`` for Bedrock. Both
are in the ``llm`` extra, and are imported only when the model is asked, so
the agent process can import this module without them.
"""

import os
import re
import time
from typing import Any, List, Optional, Tuple

# Times a request is tried again when the provider's content filter wrongly
# refuses it, which Bedrock sometimes does
FILTER_ATTEMPTS = 4
# Times instructor sends an invalid answer back to the model
VALIDATION_RETRIES = 3


def _secrets() -> List[str]:
    """Return the values of environment variables that look like credentials."""
    pattern = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
    return [
        value
        for name, value in os.environ.items()
        if pattern.search(name) and len(value) >= 8
    ]


def redact(text: str) -> str:
    """Return text with the values of credential variables replaced."""
    for secret in sorted(_secrets(), key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    return text


def ask(
    system: str,
    prompt: str,
    response_model: Any,
    model: str,
    timeout: float = 120,
    reasoning_effort: Optional[str] = None,
    correction: Optional[Tuple[Any, str]] = None,
    fix: str = "with an answer that fixes this",
) -> Any:
    """Return the model's answer to a prompt, as an instance of ``response_model``.

    ``system`` is the system prompt, which says what to answer and how.
    ``model`` is a litellm model string, such as
    ``bedrock/us.anthropic.claude-sonnet-5-5`` or ``ollama_chat/qwen3:8b``.
    Models that cannot be made to call a tool, as some Bedrock models cannot,
    are asked to, which ``drop_params`` lets litellm do.

    ``reasoning_effort``, if given, is passed to litellm, which sets how much
    a model reasons before answering. ``"none"`` turns reasoning off for
    Ollama's Qwen and Gemma models, and ``"low"`` keeps it short for GPT-OSS,
    which cannot turn it off. Reasoning is slow without a GPU. Providers that
    do not take it drop it.

    ``correction`` is an earlier answer and why it could not be used, which
    the model is told so it can answer again ``fix``.

    Raises
    ------
    RuntimeError
        If the model cannot be reached or gives no valid answer. The message
        holds no credentials.
    """
    import instructor
    import litellm

    # litellm otherwise prints help to standard output with each error
    litellm.suppress_debug_info = True

    options = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}

    def completion(**kwargs):
        return litellm.completion(drop_params=True, **options, **kwargs)

    client = instructor.from_litellm(completion)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    if correction is not None:
        earlier, reason = correction
        messages += [
            {"role": "assistant", "content": earlier.model_dump_json()},
            {
                "role": "user",
                "content": f"That answer could not be used: {reason}. Answer again "
                f"{fix}.",
            },
        ]
    attempt = 0
    while True:
        attempt += 1
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                response_model=response_model,
                max_retries=VALIDATION_RETRIES,
                timeout=timeout,
            )
        except Exception as e:
            message = redact(str(e))
            if "content filtering policy" in message.lower() and (
                attempt < FILTER_ATTEMPTS
            ):
                time.sleep(2**attempt)
                continue
            # The original error can hold the request, so it is not chained
            raise RuntimeError(
                f"The LLM request failed: {type(e).__name__}: {message}"
            ) from None
