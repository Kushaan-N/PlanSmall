# Qwen/Qwen3-4B-Instruct-2507 (fresh)

| group | n/seed | success_rate | illegal_rate | efficiency_ratio | tokens_per_plan | parse_rate |
|---|---|---|---|---|---|---|
| easy | 500 | 0.676 ± 0.021 | 0.245 ± 0.018 | 2.105 ± 0.033 | 70.9 ± 1.1 | 0.996 ± 0.003 |
| medium | 500 | 0.245 ± 0.008 | 0.640 ± 0.009 | 1.706 ± 0.023 | 124.4 ± 0.4 | 0.995 ± 0.003 |
| hard | 500 | 0.002 ± 0.002 | 0.967 ± 0.005 | 1.107 ± 0.152 | 184.6 ± 0.3 | 0.990 ± 0.006 |
| heldout | 500 | 0.009 ± 0.001 | 0.817 ± 0.006 | 1.443 ± 0.105 | 167.5 ± 1.0 | 0.992 ± 0.003 |
| all | 2000 | 0.233 ± 0.006 | 0.667 ± 0.008 | 1.992 ± 0.022 | 136.8 ± 0.1 | 0.993 ± 0.001 |

Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.
