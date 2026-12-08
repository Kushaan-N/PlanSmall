# Contamination check

- train: `/data/sft/train.jsonl` (5500 rows: 5000 scene rows, 500 general rows)
- eval: `/data/eval/test.jsonl` (2000 scenes)

| check | matches |
|---|---|
| exact (objects + goal + normalized instruction) | 0 |
| near-duplicate (same object layout + shared instruction 13-gram; general rows: any 13-gram) | 0 |
| same object layout only (different goal or wording; informational) | 7 |
| shared instruction 13-gram only (different scene; template overlap, informational) | 202 |
