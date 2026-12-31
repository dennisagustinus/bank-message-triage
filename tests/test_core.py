import json

import pytest

from triage.core import PermanentError, Reply, TransientError, triage
from triage.evaluate import mcnemar
from triage.models import TEAM, Intent, Message

TEXT = "I was charged twice for one purchase, please give the second payment back."


def message(text=TEXT):
    return Message(message_id="1", sent_at="2026-12-28T00:00:00Z", text=text)


def answer(**changes):
    out = {
        "intent": "transaction_charged_twice",
        "second_choice": None,
        "summary": "Charged twice for one purchase.",
        "urgency": "medium",
        "quote": "charged twice for one purchase",
    }
    return json.dumps(out | changes)


class Fake:
    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)

    def classify(self, _text):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return Reply(r, 100, 10)


def run(*replies, text=TEXT):
    waits = []
    return triage(message(text), Fake(*replies), sleep=waits.append), waits


def test_clear_answer_is_routed_to_the_right_team():
    d, _ = run(answer())
    assert (d.status, d.intent, d.team) == (
        "routed",
        Intent.TRANSACTION_CHARGED_TWICE,
        "card-payments",
    )
    assert d.review_reasons == ""


def test_all_77_intents_have_one_team():
    assert len(Intent) == 77 and set(TEAM) == set(Intent)


def test_made_up_quote_goes_to_review():
    d, _ = run(answer(quote="they closed my account"))
    assert (d.status, d.review_reasons) == ("review", "quote_not_in_text")


def test_quote_check_ignores_case_and_line_breaks():
    d, _ = run(answer(quote="Charged  twice\nfor one purchase"))
    assert d.status == "routed"


def test_two_intents_or_very_short_text_go_to_review():
    d, _ = run(answer(second_choice="request_refund"))
    assert d.review_reasons == "two_possible_intents"
    d, _ = run(answer(quote="help"), text="help me")
    assert d.review_reasons == "too_short"


@pytest.mark.parametrize(
    "bad", ["not json", answer(intent="insurance"), answer(quote=""), answer(extra="x")]
)
def test_invalid_answer_is_retried_and_tokens_are_counted(bad):
    d, waits = run(bad, answer())
    assert (d.status, d.attempts, d.input_tokens, waits) == ("routed", 2, 200, [])


def test_invalid_answer_error_does_not_leak_text():
    d, _ = run(*[answer(intent="SECRET")] * 3)
    assert d.status == "failed" and d.error == "invalid_output: intent"


def test_temporary_error_waits_longer_each_time_then_fails():
    d, waits = run(*[TransientError("HTTP 429")] * 3)
    assert (d.status, d.attempts, waits) == ("failed", 3, [1, 2])


def test_permanent_error_is_not_retried():
    d, waits = run(PermanentError("HTTP 403"))
    assert (d.status, d.attempts, waits) == ("failed", 1, [])


def test_mcnemar_counts_only_messages_where_one_side_was_right():
    first = [True] * 10 + [False] * 2 + [True] * 5
    second = [False] * 10 + [True] * 2 + [True] * 5
    assert mcnemar(first, second) == {"only_first": 10, "only_second": 2, "p": 0.039}
    assert mcnemar([True], [True])["p"] == 1
