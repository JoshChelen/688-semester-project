"""One small wrapper around the Claude API, shared by all three systems.

Every system calls ask(), so they all use the same model and settings, and every
call's tokens and time get recorded the same way.

The API key is read from a .env file in the project root (gitignored), containing:
    ANTHROPIC_API_KEY=sk-ant-...
"""

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import anthropic
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MODEL = "claude-haiku-5-5"

# Haiku 5.5 "thinks" before answering by default. Low effort keeps that short:
# our questions need a few words back, not long reasoning.
EFFORT = "low"

# Room for the model's thinking plus a short answer. If it's ever hit,
# the response stops with stop_reason "max_tokens" and we flag it.
MAX_TOKENS = 2048


@dataclass
class LLMResult:
    text: str
    data: dict | None  # the parsed JSON, when a schema was given
    input_tokens: int
    output_tokens: int  # includes thinking tokens
    latency_s: float
    stop_reason: str


@lru_cache(maxsize=1)
def _client():
    # Reads ANTHROPIC_API_KEY from the environment (loaded from .env above).
    # The SDK retries rate limits and server errors automatically.
    return anthropic.Anthropic(max_retries=5)


def json_schema(**fields):
    """A JSON schema for an object whose fields are all required, e.g. json_schema(answer="string")."""
    return {
        "type": "object",
        "properties": {name: ({"type": t} if isinstance(t, str) else t) for name, t in fields.items()},
        "required": list(fields),
        "additionalProperties": False,
    }


def ask(system: str, user: str, schema: dict | None = None) -> LLMResult:
    """Send one system prompt + one user message, return the answer and its cost.

    With a schema, the API forces the reply to be JSON matching it ("structured output").
    We use this for answers: it stops the model from wrapping the answer in commentary
    like "My best guess is 25 laps", which would fail Exact Match.
    """
    output_config = {"effort": EFFORT}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}

    start = time.perf_counter()
    response = _client().messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        output_config=output_config,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    latency = time.perf_counter() - start

    # The response can start with "thinking" blocks; the answer is in the "text" blocks.
    text = "".join(block.text for block in response.content if block.type == "text").strip()

    data = None
    if schema is not None and response.stop_reason == "end_turn":
        data = json.loads(text)

    return LLMResult(
        text=text,
        data=data,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        latency_s=latency,
        stop_reason=response.stop_reason,
    )
