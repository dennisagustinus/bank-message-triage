"""Train the baseline, tune its review rule on training data, or score a classifier."""

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from .classifiers import BASELINE_PATH, load_classifier
from .core import triage
from .models import TEAM, Decision, Intent, Message


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def build_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, alpha=0.1, class_weight="balanced"),
    )


def train(path: Path) -> None:
    import joblib

    rows = read(path)
    model = build_model()
    model.fit([r["text"] for r in rows], [r["label"] for r in rows])
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BASELINE_PATH)
    print(f"trained on {len(rows)} messages")


def tune(path: Path) -> None:
    """Five-fold check on training data only, so the test set stays unseen."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    rows = read(path)
    texts, labels = [r["text"] for r in rows], np.array([r["label"] for r in rows])
    folds = StratifiedKFold(5, shuffle=True, random_state=7)
    p = cross_val_predict(build_model(), texts, labels, cv=folds, method="predict_proba", n_jobs=-1)
    hit = np.unique(labels)[p.argmax(axis=1)] == labels
    top = np.sort(p, axis=1)
    margin, words = top[:, -1] - top[:, -2], np.array([len(t.split()) for t in texts])
    print(f"all messages: accuracy {hit.mean():.3f}")
    print("margin  routed  accuracy_routed  accuracy_review")
    for m in np.arange(0.05, 0.65, 0.05):
        keep = margin >= m
        good, unsure = hit[keep].mean(), hit[~keep].mean()
        print(f"{m:.2f}    {keep.mean():.3f}   {good:.3f}            {unsure:.3f}")
    print("words   n      accuracy")
    for lo, hi in ((1, 3), (4, 4), (5, 5), (6, 7), (8, 10), (11, 20), (21, 999)):
        s = (words >= lo) & (words <= hi)
        n, hits = int(s.sum()), int(hit[s].sum())
        print(f"{lo}-{hi}   {n}   {hits / n:.3f}   {wilson(hits, n)}")


def wilson(hits: int, n: int) -> list[float] | None:
    """95% interval for a share, so small samples do not look more certain than they are."""
    if not n:
        return None
    z, p = 1.96, hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(mid - half, 3), round(mid + half, 3)]


def score(labels: list[str], decisions: list, price_in: float, price_out: float) -> dict:
    def part(pairs):
        hits = sum(d.intent == y for y, d in pairs)
        teams = sum(d.team == TEAM[Intent(y)] for y, d in pairs)
        n = len(pairs)
        return {
            "n": n,
            "accuracy": round(hits / n, 3) if n else None,
            "ci95": wilson(hits, n),
            "team_accuracy": round(teams / n, 3) if n else None,
        }

    pairs = list(zip(labels, decisions, strict=True))
    f1 = {}
    for c in sorted(set(labels)):
        tp = sum(y == c and d.intent == c for y, d in pairs)
        guessed = sum(d.intent == c for _, d in pairs)
        f1[c] = round(2 * tp / (guessed + labels.count(c)), 3)
    tokens_in = sum(d.input_tokens for d in decisions)
    tokens_out = sum(d.output_tokens for d in decisions)
    cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
    return {
        "model": decisions[0].model,
        "all": part(pairs),
        "routed": part([x for x in pairs if x[1].status == "routed"]),
        "review": part([x for x in pairs if x[1].status == "review"]),
        "failed": sum(d.status == "failed" for d in decisions),
        "macro_f1": round(statistics.mean(f1.values()), 3),
        "f1": f1,
        "median_latency_ms": statistics.median(d.latency_ms for d in decisions),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "usd_per_1000": round(cost / len(decisions) * 1000, 4) if price_in or price_out else None,
    }


def pick(rows: list[dict], per_class: int | None) -> list[dict]:
    """The same number of messages from every intent, always the same ones."""
    if not per_class:
        return rows
    by_label = defaultdict(list)
    for r in random.Random(7).sample(rows, len(rows)):
        by_label[r["label"]].append(r)
    return [r for label in sorted(by_label) for r in by_label[label][:per_class]]


def pacer(per_minute: float | None):
    """Return a function that blocks until the next call is allowed."""
    lock, state = Lock(), {"next": 0.0}

    def wait() -> None:
        if not per_minute:
            return
        with lock:
            start = max(time.monotonic(), state["next"])
            state["next"] = start + 60 / per_minute
        time.sleep(max(0.0, start - time.monotonic()))

    return wait


def classify_all(rows, classifier, saved: Path, threads: int, rpm: float | None) -> dict:
    """Save every answer at once, so a run that hits a daily limit can continue later."""
    done = {}
    if saved.exists():
        done = {d.message_id: d for d in map(Decision.model_validate, read(saved))}
        done = {k: d for k, d in done.items() if d.status != "failed"}
    todo = [r for r in rows if r["message_id"] not in done]
    wait, lock, failures = pacer(rpm), Lock(), 0

    def one(r: dict) -> None:
        nonlocal failures
        if failures >= 5:
            return
        wait()
        message = Message(message_id=r["message_id"], text=r["text"], sent_at=datetime.now(UTC))
        d = triage(message, classifier, sleep=lambda s: time.sleep(s * 5))
        with lock:
            failures = failures + 1 if d.status == "failed" else 0
            done[d.message_id] = d
            with saved.open("a") as f:
                f.write(d.model_dump_json() + "\n")

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, todo))
    return done


def mcnemar(first: list[bool], second: list[bool]) -> dict:
    """Exact test on the messages where only one of the two classifiers was right."""
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return {
        "only_first": only_first,
        "only_second": only_second,
        "p": float(f"{min(1, 2 * tail):.2g}"),
    }


def cascade(a) -> None:
    """The baseline answers first. Gemini only sees what the baseline would send to review.

    Messages from the `score --per-class` sample are left out, because the idea came from them.
    """
    everything = read(Path("data/test.jsonl"))
    seen = {r["message_id"] for r in pick(everything, a.per_class)} if a.per_class else set()
    rows = [r for r in everything if r["message_id"] not in seen]
    base_path = Path("state/predictions-baseline-tfidf-logreg-test.jsonl")
    base = {d.message_id: d for d in map(Decision.model_validate, read(base_path))}
    unsure = [r for r in rows if base[r["message_id"]].status != "routed"]
    print(f"{len(rows)} fresh messages, {len(unsure)} go to Gemini", flush=True)

    classifier = load_classifier("gemini")
    name = f"cascade-{classifier.name}-test{'-' + a.run if a.run else ''}"
    saved = Path(f"state/predictions-{name}.jsonl")
    second = classify_all(unsure, classifier, saved, a.threads, a.rpm)
    left = [
        r
        for r in unsure
        if r["message_id"] not in second or second[r["message_id"]].status == "failed"
    ]
    if left:
        print(f"{len(left)} of {len(unsure)} left. Run again to continue.")
        return

    def report(part: list[dict], decisions: dict) -> dict:
        found = [decisions[r["message_id"]] for r in part]
        return score([r["label"] for r in part], found, a.price_in, a.price_out)

    def hits(decisions: dict) -> list[bool]:
        return [decisions[r["message_id"]].intent == r["label"] for r in unsure]

    result = {
        "fresh_messages": len(rows),
        "gemini_calls": len(unsure),
        "baseline": report(rows, base),
        "cascade": report(rows, base | second),
        "unsure_baseline": report(unsure, base),
        "unsure_gemini": report(unsure, second),
        "mcnemar_baseline_vs_cascade": mcnemar(hits(base), hits(second)),
    }
    Path(f"docs/results-{name}-{len(rows)}.json").write_text(json.dumps(result, indent=2) + "\n")
    short = {
        k: {x: y for x, y in v.items() if x != "f1"} if isinstance(v, dict) else v
        for k, v in result.items()
    }
    print(json.dumps(short, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "tune", "score", "cascade"])
    p.add_argument("--backend", default="baseline", choices=["baseline", "gemini"])
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--per-class", type=int, help="messages per intent, default all")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rpm", type=float, help="most messages per minute")
    p.add_argument("--run", default="", help="extra name, to keep different prompts apart")
    p.add_argument("--price-in", type=float, default=0, help="USD per million input tokens")
    p.add_argument("--price-out", type=float, default=0, help="USD per million output tokens")
    a = p.parse_args()

    if a.action == "train":
        return train(Path("data/train.jsonl"))
    if a.action == "tune":
        return tune(Path("data/train.jsonl"))
    if a.action == "cascade":
        return cascade(a)

    rows = pick(read(Path(f"data/{a.split}.jsonl")), a.per_class)
    classifier = load_classifier(a.backend)
    name = f"{classifier.name}-{a.split}{'-' + a.run if a.run else ''}"
    saved = Path(f"state/predictions-{name}.jsonl")
    if a.backend == "baseline":
        saved.unlink(missing_ok=True)
    done = classify_all(rows, classifier, saved, a.threads, a.rpm)
    missing = [r for r in rows if done.get(r["message_id"], None) is None]
    if missing:
        print(f"stopped after repeated failures, {len(missing)} left. Run again to continue.")
    rows = [r for r in rows if r["message_id"] in done]
    decisions = [done[r["message_id"]] for r in rows]
    result = score([r["label"] for r in rows], decisions, a.price_in, a.price_out)
    if a.split == "test" and not missing:
        Path("docs").mkdir(exist_ok=True)
        Path(f"docs/results-{name}-{len(rows)}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    print(json.dumps(result | {"f1": "see docs"}, indent=2))


if __name__ == "__main__":
    main()
