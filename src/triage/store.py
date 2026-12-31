"""Append-only storage. dbt keeps the latest row per message, so replays are harmless."""

import json
import os
from collections.abc import Iterable
from pathlib import Path

from .models import Decision, Message

MESSAGE_COLUMNS = {
    "message_id": "STRING",
    "sent_at": "TIMESTAMP",
    "text": "STRING",
}
DECISION_COLUMNS = {
    "message_id": "STRING",
    "status": "STRING",
    "intent": "STRING",
    "team": "STRING",
    "urgency": "STRING",
    "summary": "STRING",
    "quote": "STRING",
    "review_reasons": "STRING",
    "error": "STRING",
    "model": "STRING",
    "attempts": "INT64",
    "input_tokens": "INT64",
    "output_tokens": "INT64",
    "latency_ms": "INT64",
    "processed_at": "TIMESTAMP",
}
TABLES = {"raw_messages": MESSAGE_COLUMNS, "raw_decisions": DECISION_COLUMNS}


class DuckDBStore:
    TYPES = {"STRING": "VARCHAR", "INT64": "BIGINT", "TIMESTAMP": "TIMESTAMPTZ"}

    def __init__(self, path: str | None = None):
        self.path = Path(path or os.getenv("DUCKDB_PATH", "state/triage.duckdb"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            for table, columns in TABLES.items():
                spec = ", ".join(f"{c} {self.TYPES[t]}" for c, t in columns.items())
                db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({spec})")

    def _connect(self):
        import duckdb

        return duckdb.connect(str(self.path))

    def done_ids(self, ids: Iterable[str]) -> set[str]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT DISTINCT message_id FROM raw_decisions "
                "WHERE status <> 'failed' AND message_id IN (SELECT unnest(?::VARCHAR[]))",
                [list(ids)],
            ).fetchall()
        return {r[0] for r in rows}

    def append(self, messages: list[Message], decisions: list[Decision]) -> None:
        with self._connect() as db:
            db.begin()
            for table, rows in (("raw_messages", messages), ("raw_decisions", decisions)):
                columns = list(TABLES[table])
                if rows:
                    db.executemany(
                        f"INSERT INTO {table} ({', '.join(columns)}) "
                        f"VALUES ({', '.join('?' * len(columns))})",
                        [[r.model_dump(mode="json")[c] for c in columns] for r in rows],
                    )
            db.commit()


class BigQueryStore:
    """Uses load jobs, not streaming inserts, so it also works in the free sandbox."""

    def __init__(self, project: str | None = None, dataset: str | None = None):
        from google.cloud import bigquery

        self._bq = bigquery
        self._client = bigquery.Client(project=project or os.environ["BQ_PROJECT"])
        name = dataset or os.getenv("BQ_DATASET", "message_triage")
        self._dataset = f"{self._client.project}.{name}"
        self._client.create_dataset(self._dataset, exists_ok=True)
        for table, columns in TABLES.items():
            t = bigquery.Table(
                f"{self._dataset}.{table}",
                schema=[bigquery.SchemaField(c, kind) for c, kind in columns.items()],
            )
            partition = "sent_at" if table == "raw_messages" else "processed_at"
            t.time_partitioning = bigquery.TimePartitioning(
                field=partition, type_=bigquery.TimePartitioningType.MONTH
            )
            t.clustering_fields = ["message_id"]
            self._client.create_table(t, exists_ok=True)

    def done_ids(self, ids: Iterable[str]) -> set[str]:
        job = self._client.query(
            f"SELECT DISTINCT message_id FROM `{self._dataset}.raw_decisions` "
            "WHERE status != 'failed' AND message_id IN UNNEST(@ids)",
            job_config=self._bq.QueryJobConfig(
                query_parameters=[self._bq.ArrayQueryParameter("ids", "STRING", list(ids))]
            ),
        )
        return {r.message_id for r in job.result()}

    def append(self, messages: list[Message], decisions: list[Decision]) -> None:
        for table, rows in (("raw_messages", messages), ("raw_decisions", decisions)):
            if rows:
                self._client.load_table_from_json(
                    [json.loads(r.model_dump_json()) for r in rows],
                    f"{self._dataset}.{table}",
                    job_config=self._bq.LoadJobConfig(
                        schema=[self._bq.SchemaField(c, k) for c, k in TABLES[table].items()],
                        write_disposition="WRITE_APPEND",
                    ),
                ).result()


def load_store():
    kind = os.getenv("TRIAGE_STORE", "duckdb")
    if kind == "duckdb":
        return DuckDBStore()
    if kind == "bigquery":
        return BigQueryStore()
    raise ValueError(f"unknown store: {kind}")
