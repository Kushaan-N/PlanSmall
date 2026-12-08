# Qwen/Qwen3-4B-Instruct-2507 + /ckpts/sft/checkpoint-70 (test)

| group | n/seed | success_rate | illegal_rate | efficiency_ratio | tokens_per_plan | parse_rate |
|---|---|---|---|---|---|---|
| medium | 200 | 0.803 ± 0.006 | 0.163 ± 0.006 | 1.063 ± 0.009 | 62.7 ± 0.3 | 1.000 ± 0.000 |
| all | 200 | 0.803 ± 0.006 | 0.163 ± 0.006 | 1.063 ± 0.009 | 62.7 ± 0.3 | 1.000 ± 0.000 |

Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.
