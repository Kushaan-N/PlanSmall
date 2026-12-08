# Qwen/Qwen3-4B-Instruct-2507 + /ckpts/sft/checkpoint-70 (test)

| group | n/seed | success_rate | illegal_rate | efficiency_ratio | tokens_per_plan | parse_rate |
|---|---|---|---|---|---|---|
| easy | 500 | 0.895 ± 0.010 | 0.105 ± 0.010 | 1.047 ± 0.008 | 28.0 ± 0.1 | 1.000 ± 0.000 |
| medium | 500 | 0.787 ± 0.013 | 0.177 ± 0.017 | 1.063 ± 0.001 | 62.6 ± 0.3 | 1.000 ± 0.000 |
| hard | 500 | 0.341 ± 0.017 | 0.571 ± 0.010 | 1.015 ± 0.003 | 104.7 ± 0.4 | 0.996 ± 0.003 |
| heldout | 500 | 0.161 ± 0.014 | 0.737 ± 0.012 | 1.039 ± 0.005 | 111.1 ± 0.6 | 0.998 ± 0.002 |
| all | 2000 | 0.546 ± 0.008 | 0.398 ± 0.007 | 1.047 ± 0.003 | 76.6 ± 0.3 | 0.998 ± 0.001 |

Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.
