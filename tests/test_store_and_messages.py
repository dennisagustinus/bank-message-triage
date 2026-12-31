import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from triage.core import Reply, TransientError
from triage.dataset import clean_train, label, prompt_examples
from triage.evaluate import classify_all, pick, score, wilson
from triage.models import Decision, Message
from triage.store import DuckDBStore
from triage.stream import split_valid


def decision(cid, status="routed", **kw):
    return Decision(
        message_id=cid, status=status, model="m", attempts=1, processed_at=datetime.now(UTC), **kw
    )


def test_failed_messages_can_be_replayed_but_finished_ones_are_skipped(tmp_path):
    store = DuckDBStore(tmp_path / "t.duckdb")
    c = [Message(message_id=i, sent_at="2026-12-28T00:00:00Z", text="x") for i in ("1", "2", "3")]
    store.append(c, [decision("1"), decision("2", "failed"), decision("3", "review")])
    assert store.done_ids(["1", "2", "3", "4"]) == {"1", "3"}


def test_broken_messages_are_separated_and_copies_collapse():
    good = json.dumps({"message_id": "1", "sent_at": "2026-12-28T00:00:00Z", "text": "x"})
    rows = [
        SimpleNamespace(key="1", value=good),
        SimpleNamespace(key="1", value=good),
        SimpleNamespace(key="2", value="{oops"),
        SimpleNamespace(key=None, value=None),
    ]
    valid, dead = split_valid(rows)
    assert list(valid) == ["1"]
    assert [k for k, _ in dead] == ["2", ""]
    assert json.loads(dead[0][1])["payload"] == "{oops"


def test_training_data_drops_repeats_and_anything_in_the_test_set():
    train = pd.DataFrame({"text": ["Where is my card?", "where is  my card?", "Top up", "Fees?"]})
    test = pd.DataFrame({"text": ["top up"]})
    assert list(clean_train(train, test)["text"]) == ["Where is my card?", "Fees?"]


def test_odd_source_labels_are_cleaned_and_unknown_ones_raise():
    assert label("reverted_card_payment?") == "reverted_card_payment"
    assert label("Refund_not_showing_up") == "refund_not_showing_up"
    with pytest.raises(ValueError):
        label("mortgage")


def test_score_separates_routed_from_review():
    d = [
        decision("1", intent="card_arrival", team="cards"),
        decision("2", intent="card_arrival", team="cards"),
        decision("3", "review", intent="card_arrival", team="cards"),
        decision("4", "failed"),
    ]
    r = score(["card_arrival", "card_arrival", "change_pin", "card_arrival"], d, 0, 0)
    assert r["all"]["accuracy"] == 0.5
    assert r["all"]["team_accuracy"] == 0.75
    assert r["routed"]["accuracy"] == 1 and r["review"]["accuracy"] == 0
    assert r["failed"] == 1 and r["f1"]["card_arrival"] == 0.667


def test_wilson_interval():
    assert wilson(0, 0) is None
    assert wilson(50, 100) == [0.404, 0.596]


def test_pick_takes_the_same_number_from_every_intent():
    rows = [{"message_id": str(i), "label": "ab"[i % 2]} for i in range(20)]
    chosen = pick(rows, 3)
    assert [r["label"] for r in chosen] == ["a"] * 3 + ["b"] * 3
    assert chosen == pick(rows, 3)


def test_an_interrupted_evaluation_continues_without_asking_again(tmp_path, monkeypatch):
    monkeypatch.setattr("triage.evaluate.time.sleep", lambda _s: None)

    class Limited:
        name = "limited"
        calls, limit = 0, 3

        def classify(self, _text):
            self.calls += 1
            if self.calls > self.limit:
                raise TransientError("HTTP 429")
            return Reply(
                '{"intent": "card_arrival", "summary": "s", "urgency": "low", "quote": "my card"}'
            )

    rows = [{"message_id": str(i), "text": "Where is my card?"} for i in range(20)]
    model, saved = Limited(), tmp_path / "p.jsonl"
    first = classify_all(rows, model, saved, 1, None)
    assert sum(d.status == "routed" for d in first.values()) == 3 and len(first) == 8
    model.calls, model.limit = 0, 99
    second = classify_all(rows, model, saved, 1, None)
    assert model.calls == 17 and all(d.status == "routed" for d in second.values())


def test_prompt_examples_leave_out_the_messages_used_to_try_prompts():
    rows = [{"message_id": str(i), "text": f"t{i}", "label": "a"} for i in range(4)]
    trial = pick(rows, 1)[0]["text"]
    examples = prompt_examples(pd.DataFrame(rows))["a"]
    assert len(examples) == 3 and trial not in examples
