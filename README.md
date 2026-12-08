# PlanSmall

A small LoRA-tuned model that plans tabletop robot tasks as JSON primitives, verified by a pure-Python
symbolic simulator (`tabletop_sim`). Entry for the White Circle Halo post-training competition.

## Install and test (any machine, no GPU)

```bash
pip install -e ".[dev]"
pytest -q
```

## Simulator API

```python
from tabletop_sim import generate, execute, optimal_plan
scene = generate(seed=0, difficulty="hard")      # easy | medium | hard | heldout
print(scene.to_prompt())                          # the only prompt format
result = execute(scene, model_output_text)        # Result(success, n_actions, n_illegal, parsed, first_error)
```

## Eval

Plain command (judges' path, inside the Halo eval image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`
or any environment with `vllm` or `transformers`):

```bash
python -m plansmall.eval.run --model Qwen/Qwen3-4B-Instruct-2507 --split test --seeds 0 1 2 --out results/base
python -m plansmall.eval.run --model Qwen/Qwen3-4B-Instruct-2507 --fresh --n 2000 --seed-offset 2000000 --out results/base_fresh
python -m plansmall.eval.run --model <base> --adapter <adapter_dir> --split test --seeds 0 1 2 --out results/<tag>
```

Options: `--difficulties medium --n-per-difficulty 200` (subset), `--backend vllm|hf|oracle`
(`oracle` emits optimal plans; a CPU-only pipeline check). Outputs: `metrics.json`, `metrics.md`,
`samples.jsonl` in the `--out` directory. The fixed test set is `data/eval/test.jsonl` (seeds 1,000,000 to
1,001,999, 500 per difficulty); regenerate it with `python -m plansmall.eval.run --write-test-set`.

Same command through Modal (H100, Halo eval image):

```bash
modal run modal_app/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --tag base
modal volume get plansmall-results base/ ./results/base/
```

## Modal setup check

```bash
modal run modal_app/common.py::hello        # training image: GPU, driver, torch, halo CLI, volumes
modal run modal_app/common.py::hello_eval   # eval image: torch, vllm, project import
```
