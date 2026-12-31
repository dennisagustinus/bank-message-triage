"""Topics and message sending."""

import argparse
import json
import os
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
INCOMING = "messages.incoming"
DEAD_LETTER = "messages.dead-letter"


def create_topics() -> None:
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    topics = [NewTopic(INCOMING, 3, 1), NewTopic(DEAD_LETTER, 1, 1)]
    for topic, future in admin.create_topics(topics).items():
        try:
            future.result(30)
            print(f"created {topic}")
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def send(topic: str, messages: Iterable[tuple[str, str]], delay: float = 0) -> int:
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": BOOTSTRAP, "enable.idempotence": True})
    failures = []

    def on_delivery(err, _msg):
        if err:
            failures.append(str(err))

    n = 0
    for key, value in messages:
        producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
        producer.poll(0)
        n += 1
        if delay:
            time.sleep(delay)
    left = producer.flush(30)
    if failures or left:
        raise RuntimeError(f"{len(failures) + left} messages were not delivered to {topic}")
    return n


def stamp(row: dict) -> str:
    """The source has no dates, so sent_at is the real moment the message enters Kafka."""
    return json.dumps(row | {"sent_at": datetime.now(UTC).isoformat()})


def main() -> None:
    p = argparse.ArgumentParser(description="Send messages from a JSONL file to Kafka")
    p.add_argument("file", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--delay", type=float, default=0, help="seconds between messages")
    a = p.parse_args()
    create_topics()
    rows = [json.loads(x) for x in a.file.read_text().splitlines()[: a.limit]]
    n = send(INCOMING, ((r["message_id"], stamp(r)) for r in rows), a.delay)
    print(f"sent {n} messages")


if __name__ == "__main__":
    main()
