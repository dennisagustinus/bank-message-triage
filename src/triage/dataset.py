"""Build the train, test and demo files from Banking77 (PolyAI, CC BY 4.0)."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .classifiers import EXAMPLES
from .evaluate import pick
from .models import Intent

RAW = Path("data/raw/banking77")
SOURCE = "https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data"


def label(category: str) -> str:
    """Two source labels carry a capital letter or a question mark. Unknown ones raise."""
    return Intent(category.lower().rstrip("?")).value


def same_text(text: str) -> str:
    return " ".join(text.lower().split())


def load(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["text"] = df["text"].str.strip()
    df["label"] = df["category"].map(label)
    df["message_id"] = [f"{prefix}-{i:05d}" for i in range(1, len(df) + 1)]
    return df[["message_id", "text", "label"]]


def clean_train(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated texts, and texts that also appear in the test set."""
    key = train["text"].map(same_text)
    return train[~key.duplicated() & ~key.isin(set(test["text"].map(same_text)))]


def prompt_examples(train: pd.DataFrame, count: int = 3) -> dict[str, list[str]]:
    """Examples for the LLM prompt. Messages used to try out prompts are left out."""
    trial = {r["message_id"] for r in pick(train.to_dict("records"), 1)}
    rest = train[~train["message_id"].isin(trial)].sample(frac=1, random_state=11)
    groups = rest.groupby("label")["text"]
    return {name: [" ".join(t.split()) for t in texts.head(count)] for name, texts in groups}


def write(df: pd.DataFrame, path: Path) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in df.to_dict("records")))


def main() -> None:
    raw_train, test = load(RAW / "train.csv", "train"), load(RAW / "test.csv", "test")
    train = clean_train(raw_train, test)
    out = Path("data")
    write(train, out / "train.jsonl")
    write(test, out / "test.jsonl")
    # The demo stream is the test set without its labels, so the stream can be checked afterwards.
    write(test.drop(columns="label"), out / "demo.jsonl")
    EXAMPLES.write_text(json.dumps(prompt_examples(train), indent=1) + "\n")
    report = {
        "source": SOURCE,
        "train_before_cleaning": len(raw_train),
        "train": len(train),
        "test": len(test),
        "intents": len(set(test["label"])),
        "smallest_train_class": min(Counter(train["label"]).values()),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
