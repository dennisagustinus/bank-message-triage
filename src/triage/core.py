"""Turn one message into one decision. No Kafka, Spark or database in here."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from pydantic import ValidationError

from .models import TEAM, Decision, Message, ModelOutput

# In the training data short messages are only slightly harder, so this just stops "help me".
MIN_WORDS = 3


class TransientError(Exception):
    """Worth retrying: rate limit, timeout, server error."""


class PermanentError(Exception):
    """Retrying will not help: bad credentials, blocked content."""


@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class Classifier(Protocol):
    name: str

    def classify(self, text: str) -> Reply: ...


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def review_reasons(text: str, out: ModelOutput) -> list[str]:
    reasons = []
    if _squash(out.quote) not in _squash(text):
        reasons.append("quote_not_in_text")
    if out.second_choice and out.second_choice != out.intent:
        reasons.append("two_possible_intents")
    if len(text.split()) < MIN_WORDS:
        reasons.append("too_short")
    return reasons


def triage(
    message: Message,
    classifier: Classifier,
    max_attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> Decision:
    started = time.monotonic()
    tokens_in = tokens_out = 0
    error = None
    attempt = 0

    def finish(**fields) -> Decision:
        return Decision(
            message_id=message.message_id,
            model=classifier.name,
            attempts=attempt,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            latency_ms=int((time.monotonic() - started) * 1000),
            processed_at=datetime.now(UTC),
            **fields,
        )

    for attempt in range(1, max_attempts + 1):
        try:
            reply = classifier.classify(message.text)
            tokens_in += reply.input_tokens
            tokens_out += reply.output_tokens
            out = ModelOutput.model_validate_json(reply.text)
        except PermanentError as e:
            return finish(status="failed", error=f"permanent: {e}"[:300])
        except TransientError as e:
            error = f"transient: {e}"
            if attempt < max_attempts:
                sleep(2 ** (attempt - 1))
            continue
        except ValidationError as e:
            # Name the bad fields only: the message itself can echo customer text.
            fields = sorted({".".join(map(str, x["loc"])) or "json" for x in e.errors()})
            error = f"invalid_output: {', '.join(fields)}"
            continue

        reasons = review_reasons(message.text, out)
        return finish(
            status="review" if reasons else "routed",
            intent=out.intent,
            team=TEAM[out.intent],
            urgency=out.urgency,
            summary=out.summary,
            quote=out.quote,
            review_reasons=",".join(reasons),
        )

    return finish(status="failed", error=error[:300])
