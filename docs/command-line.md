# From the command line

Run a prompt over a CSV, JSON or Parquet file without writing Python.

The examples continue from the [README](../README.md): `flow` is a `DFlow` object and `df` is a
DataFrame with a `review` column.

Installing DFlow also gives you a `dflow` command, for when you have a file and don't want to
write Python.

```bash
export ANTHROPIC_API_KEY=sk-...
dflow run reviews.csv \
  --prompt "Sentiment of this review: {review}" \
  --labels "positive,negative,neutral" \
  --column sentiment \
  --out labelled.csv \
  --model anthropic:claude-haiku-5-5
```

```text
DFlow: 100%|██████████| 3/3 [00:01<00:00,  2.35row/s]
dflow: wrote labelled.csv (3 rows: 701 input tokens, 34 output tokens)
```

```text
review,stars,sentiment
The food was amazing!,5,positive
Service was slow and the soup was cold.,2,negative
I live in Malaysia.,3,neutral
```

- Files can be `.csv`, `.tsv`, `.jsonl`, `.json` or `.parquet`, for reading and for writing.
- `--labels` picks from a list. `--type int`, `float` or `bool` gives a number or a yes/no.
  With neither you get text.
- `--cache answers.jsonl` keeps answers so a rerun resumes, `--token-budget` caps spending,
  `--web-search` and `--web-fetch` let the model use the web, and `--skip-failed` leaves a
  failed row empty where the default stops at the first failure.
- Set `DFLOW_MODEL` once to leave out `--model`. Run `dflow run --help` for the full list.
