# Qwen/Qwen3-4B-Instruct-2507 (test)

| group | n/seed | success_rate | illegal_rate | efficiency_ratio | tokens_per_plan | parse_rate |
|---|---|---|---|---|---|---|
| easy | 500 | 0.687 ± 0.015 | 0.218 ± 0.012 | 2.141 ± 0.025 | 69.8 ± 0.7 | 0.994 ± 0.003 |
| medium | 500 | 0.263 ± 0.001 | 0.610 ± 0.000 | 1.684 ± 0.013 | 119.6 ± 1.1 | 0.993 ± 0.002 |
| hard | 500 | 0.006 ± 0.000 | 0.964 ± 0.009 | 1.495 ± 0.161 | 186.2 ± 0.6 | 0.984 ± 0.005 |
| heldout | 500 | 0.008 ± 0.000 | 0.809 ± 0.003 | 1.333 ± 0.143 | 168.1 ± 2.3 | 0.993 ± 0.004 |
| all | 2000 | 0.241 ± 0.004 | 0.650 ± 0.003 | 2.006 ± 0.020 | 135.9 ± 0.1 | 0.991 ± 0.002 |

Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.
