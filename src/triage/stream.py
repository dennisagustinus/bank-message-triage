"""Spark Structured Streaming job: Kafka in, decisions out, broken messages to a dead letter topic.

Delivery is at least once. A batch that is replayed after a crash skips every message that
already has a decision, so nobody pays for the same LLM call twice.
"""

import argparse
import json
import os
import sys

import pandas as pd
from pydantic import ValidationError
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from . import kafka
from .classifiers import load_classifier
from .core import triage
from .models import Decision, Message
from .store import load_store

KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:{version}"
_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = load_classifier()
    return _classifier


def classify_partition(frames):
    for frame in frames:
        out = [
            triage(Message.model_validate_json(v), _get_classifier()).model_dump_json()
            for v in frame["value"]
        ]
        yield pd.DataFrame({"decision": out})


def split_valid(rows) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return valid payloads by message id, plus dead letters for the rest."""
    valid, dead = {}, []
    for row in rows:
        try:
            valid[Message.model_validate_json(row.value or "").message_id] = row.value
        except ValidationError as e:
            fields = sorted({".".join(map(str, x["loc"])) or "json" for x in e.errors()})
            dead.append((row.key or "", dead_letter(row.value, f"bad_message: {fields}")))
    return valid, dead


def dead_letter(payload: str | None, reason: str) -> str:
    return json.dumps({"reason": reason, "payload": payload})


def handle_batch(batch: DataFrame, batch_id: int, store, workers: int, send=kafka.send) -> dict:
    rows = batch.select(F.col("key").cast("string"), F.col("value").cast("string")).collect()
    valid, dead = split_valid(rows)
    broken = len(dead)
    done = store.done_ids(valid) if valid else set()
    todo = {k: v for k, v in valid.items() if k not in done}

    decisions = []
    if todo:
        # One collect() only: every extra action would call the model again.
        df = batch.sparkSession.createDataFrame([(v,) for v in todo.values()], "value string")
        scored = df.repartition(workers).mapInPandas(classify_partition, "decision string")
        decisions = [Decision.model_validate_json(r.decision) for r in scored.collect()]
        store.append([Message.model_validate_json(v) for v in todo.values()], decisions)

    dead += [
        (d.message_id, dead_letter(todo[d.message_id], d.error or "unknown"))
        for d in decisions
        if d.status == "failed"
    ]
    if dead:
        send(kafka.DEAD_LETTER, dead)

    stats = {
        "batch": batch_id,
        "messages": len(rows),
        "skipped": len(rows) - len(todo) - broken,
        "routed": sum(d.status == "routed" for d in decisions),
        "review": sum(d.status == "review" for d in decisions),
        "dead_letter": len(dead),
    }
    print(json.dumps(stats), flush=True)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true", help="process what is waiting, then stop")
    p.add_argument("--max-per-batch", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--checkpoint", default="state/checkpoint")
    a = p.parse_args()

    import pyspark

    # Without this Spark may pick a VPN or container address that it cannot reach.
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    # Workers must run the same Python as this process.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("message-triage")
        .master(os.getenv("SPARK_MASTER", f"local[{a.workers}]"))
        .config("spark.jars.packages", KAFKA_PACKAGE.format(version=pyspark.__version__))
        .config("spark.jars.ivy", os.path.abspath("state/ivy"))
        .config("spark.sql.shuffle.partitions", a.workers)
        .config("spark.driver.host", os.environ["SPARK_LOCAL_IP"])
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    kafka.create_topics()
    store = load_store()

    query = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka.BOOTSTRAP)
        .option("subscribe", kafka.INCOMING)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", a.max_per_batch)
        .load()
        .writeStream.foreachBatch(lambda df, i: handle_batch(df, i, store, a.workers))
        .option("checkpointLocation", a.checkpoint)
    )
    trigger = {"availableNow": True} if a.once else {"processingTime": "30 seconds"}
    query.trigger(**trigger).start().awaitTermination()


if __name__ == "__main__":
    main()
