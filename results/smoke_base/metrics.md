# Qwen/Qwen3-4B-Instruct-2507 (test)

| group | n/seed | success_rate | illegal_rate | efficiency_ratio | tokens_per_plan | parse_rate |
|---|---|---|---|---|---|---|
| easy | 5 | 0.600 ± 0.000 | 0.200 ± 0.000 | 1.833 ± 0.000 | 65.4 ± 0.0 | 1.000 ± 0.000 |
| medium | 5 | 0.400 ± 0.000 | 0.400 ± 0.000 | 1.450 ± 0.000 | 103.2 ± 0.0 | 1.000 ± 0.000 |
| hard | 5 | 0.000 ± 0.000 | 1.000 ± 0.000 | n/a | 192.6 ± 0.0 | 1.000 ± 0.000 |
| heldout | 5 | 0.000 ± 0.000 | 1.000 ± 0.000 | n/a | 251.8 ± 0.0 | 1.000 ± 0.000 |
| all | 20 | 0.250 ± 0.000 | 0.650 ± 0.000 | 1.680 ± 0.000 | 153.2 ± 0.0 | 1.000 ± 0.000 |

Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.
