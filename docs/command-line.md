# From the command line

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
- `--cache answers.jsonl` keeps answers so a rerun resumes, `--token-budget` caps spending (use it
  with `--cache` or `--skip-failed`, or reaching the cap writes nothing),
  `--web-search` and `--web-fetch` let the model use the web, and `--skip-failed` leaves a
  failed row empty where the default stops at the first failure.
- `--preview` prints the first three prompts and calls no model. `--estimate` runs five rows
  and prints what the whole file would use. Neither needs `--out`.
- Set `DFLOW_MODEL` once to leave out `--model`. Run `dflow run --help` for the full list.
