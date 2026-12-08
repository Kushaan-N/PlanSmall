# Training

Everything runs in the public Halo images (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training,
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` for eval). Modal is only a launcher; the plain commands
below are the same steps without it.

## SFT data (A3)

```bash
# Modal (CPU only; needs the llm-apis secret with OPENROUTER_API_KEY)
modal run modal_app/datagen.py::make_sft
modal volume get plansmall-data sft/ ./data/sft/

# Plain (OPENROUTER_API_KEY in the environment)
python -m training.data_gen.make_sft --out data/sft/train.jsonl
python -m plansmall.eval.contamination --train data/sft/train.jsonl --eval data/eval/test.jsonl
```

5,000 simulator scenes (2,000 easy from seeds 0 to 1,999, 3,000 medium from seeds 2,000 to 4,999), a seeded 40%
of them reworded by `meta-llama/llama-3.3-70b-instruct` and kept only when `qwen/qwen-2.5-72b-instruct` recovers
the same goal tuples, plus 500 rows from `allenai/tulu-3-sft-personas-instruction-following` (ODC-BY). API calls
are cached in `paraphrase_cache.jsonl` next to the output, so a rebuild with the cache reproduces the file.

## SFT (A1 smoke, A4 full)

```bash
# Modal (H100)
modal run modal_app/train.py::sft --config training/configs/sft_smoke.yaml
modal run --detach modal_app/train.py::sft --config training/configs/sft.yaml
modal volume get plansmall-ckpts sft/ ./ckpts/sft/

# Plain, inside the Halo hopper image, from this repo's root
python -m training.prepare_run --config training/configs/sft.yaml --out-config /tmp/sft.resolved.yaml
halo launch sft /tmp/sft.resolved.yaml          # add the flag prepare_run prints to resume
python -m training.prepare_run --config training/configs/sft.yaml --finalize
```

`prepare_run` makes the dataset and `output_dir` paths absolute (`halo launch` runs from the Halo checkout) and
records `run_config.json` (config, seed, git commit, Halo image, GPU) for the run.

Adapter eval:

```bash
modal run modal_app/evaluate.py::main --model Qwen/Qwen3-4B-Instruct-2507 --adapter sft/checkpoint-<N> \
    --tag sft_medium200 --extra "--difficulties medium --n-per-difficulty 200"
python -m plansmall.eval.run --model Qwen/Qwen3-4B-Instruct-2507 --adapter ckpts/sft/checkpoint-<N> \
    --split test --seeds 0 1 2 --out results/sft
```

## Reward (A5)

`training/reward.py`: `reward(scene_dict, completion_text) -> float`, coefficients in `configs/reward.yaml`.
`reward_components` returns the same value split as `objective` (success, in [0, 1]) and `shaping`
(efficiency, illegal, unparseable penalties), the form Halo's environment GRPO grade takes.
