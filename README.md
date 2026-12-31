# Bank message triage

A streaming pipeline that reads customer messages to a bank, works out what each one is about, and sends it to the right team. When the model is unsure, the message goes to a person.

On 3,080 test messages with 77 possible intents, the pipeline routed 88% automatically and got the intent right on 95.2% of those. The other 12% went to review.

## How it works

```mermaid
flowchart LR
    A[Customer messages] --> B[Kafka]
    B --> C[Spark Structured Streaming]
    C --> D{Valid message?}
    D -- no --> E[Dead letter topic]
    D -- yes --> F[Classifier: baseline or Gemini]
    F --> G{Checks pass?}
    G -- yes --> H[Routed to a team]
    G -- no --> I[Review by a person]
    F -- keeps failing --> E
    H --> J[(DuckDB or BigQuery)]
    I --> J
    J --> K[dbt models and tests]
```

A classifier returns an intent, an optional second choice, a summary, an urgency and a quote from the message. Pydantic rejects any answer that does not fit this shape, and the pipeline asks again up to three times.

A valid answer still goes to review when:

- the quote does not appear in the message
- the classifier names a second intent that fits about as well
- the message has fewer than three words

Rate limits, timeouts and server errors are retried with a growing delay. A bad API key is not, since the second call would fail the same way.

Kafka can deliver a message twice, and a batch can be replayed after a crash. The job looks up stored decisions before calling the model, so finished messages are skipped. I tested this by resending 50 messages and by replaying a batch whose checkpoint had been removed. Neither created a duplicate row.

## Results

### Baseline on the full test set

TF-IDF with logistic regression, trained on 9,992 labelled messages:

| | Messages | Correct intent | Correct team |
|---|---|---|---|
| All | 3,080 | 89.7% | 96.1% |
| Routed automatically | 2,699 | 95.2% | 98.6% |
| Sent to review | 381 | 50.9% | 79.0% |

I chose the review threshold with cross-validation on the training data, aiming for 95% correct on routed messages. The test set was not used for that choice. I also removed training messages whose text appears in the test set.

### Gemini compared with the baseline

I sampled five test messages per intent, 385 in total. Five of them never got an answer from Gemini (four connection errors, one daily limit), so this table covers the other 380. All 77 intents are included.

| Same 380 messages | Baseline | Gemini 3.5 Flash-Lite |
|---|---|---|
| Correct intent | 90.0% | 85.3% |
| Correct team | 95.0% | 94.5% |
| Routed automatically | 335 | 248 |
| Correct intent when routed | 95.8% | 94.8% |
| Median time per message | under 1 ms | 1.5 s |
| Model cost per 1,000 messages | $0 | about $1.46 |

The baseline picks the right intent more often (McNemar test, p = 0.036), but the two start from different places. The baseline learned from thousands of labelled messages, while Gemini saw three examples per intent in its prompt. Without labelled data, the baseline is not an option.

Those examples matter because some intent names mislead. `get_physical_card`, for instance, is mostly about finding a PIN. On a trial set of 77 training messages, adding examples and a stricter rule for second choices moved correct intents from 79% to 87%.

### Using both

Here the baseline answers first, and Gemini only sees the messages the baseline is unsure about. The idea came from the sample above, so I fixed the rule and tested it on the 2,695 test messages outside that sample.

| 2,695 other test messages | Baseline only | Baseline, then Gemini |
|---|---|---|
| Correct intent | 89.6% | 91.8% |
| Sent to review | 335 | 156 |
| Correct intent when routed | 95.1% | 93.9% |
| Gemini calls | 0 | 335 |
| Model cost per 1,000 messages | $0 | about $0.18 |

Gemini got 68.4% of the 335 unsure messages right, against 51.3% for the baseline (p < 0.001). Review work drops by more than half, but routed messages fall below the 95% target, because the 179 messages Gemini routed were only 78.2% correct.

So I would keep a person on all 335 and show them Gemini's answer as a suggestion. Routing stays at 95.1%, and the reviewer starts from a better guess. If fewer reviews matter more than the target, letting Gemini route is the other option. This combination exists in the evaluation only. The streaming job still runs one classifier at a time.

## Run it

You need Python 3.11 to 3.13, Java 17 and Docker. The baseline runs locally and needs no API key.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

mkdir -p data/raw/banking77
for f in train.csv test.csv; do
  curl -fsS -o data/raw/banking77/$f \
    https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/$f
done

python -m triage.dataset          # build the train, test and demo files
python -m triage.evaluate train   # train the baseline
python -m triage.evaluate score   # measure it on the test set
```

Send the demo messages through Kafka and Spark, then build the reporting tables:

```bash
docker compose up -d --wait
python -m triage.kafka data/demo.jsonl
python -m triage.stream --once
(cd dbt && dbt build --profiles-dir .)
```

`docker compose down` deletes the Kafka messages. Delete `state/checkpoint` as well before the next run, because Spark would look for the old offsets.

Run the unit tests with `pytest`.

To score Gemini, run `pip install "google-genai>=3.12"`, set `GEMINI_API_KEY`, then run:

```bash
TRIAGE_MODEL=gemini-3.5-flash-lite python -m triage.evaluate score \
  --backend gemini --per-class 5 --rpm 14

# baseline first, then Gemini on the unsure messages outside that sample
TRIAGE_MODEL=gemini-3.5-flash-lite python -m triage.evaluate cascade --per-class 5 --rpm 14
```

The second command reads the baseline results, so score the baseline first. Add `--price-in 0.30 --price-out 2.50` to include the cost, at the paid prices listed on 30 December 2026. Every answer is saved as it arrives. If you hit a daily limit, run the same command later and it continues where it stopped.

## Limits

- Banking77 has no urgency labels, so I have not measured how good the urgency field is.
- I grouped the 77 intents into seven teams myself. A real bank would bring its own list.
- The baseline quotes the opening of the message, so the quote check only means something with an LLM.
- The messages are short and in English. Results on long emails or other languages may differ.
- `docs/results-gemini-3.5-flash-lite-test-v2-385.json` counts the five unanswered messages as wrong, so its accuracy is 84.2% instead of 85.3%.
- The BigQuery store is written but has not been run yet.

## Data

The messages come from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) by PolyAI, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `src/triage/examples.json` contains 231 of its training messages, with extra spaces and line breaks removed. The dataset was introduced in Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) (2020).

## License

The code is under the [MIT License](LICENSE). The Banking77 messages, including those in `examples.json`, stay under CC BY 4.0.
