# PlanSmall: Agent Instructions

Read this whole file before writing any code. Save it at the repo root as `CLAUDE.md` (or `AGENTS.md`) so every session loads it.

## 0. Project in one paragraph

We are entering the White Circle Halo post-training competition (deadline **Dec 13, 11:59 PM PT**). We post-train a small open model (about 4B parameters, LoRA adapter) to be a tabletop robot task planner that runs locally. Input: a text description of a tabletop scene plus a natural-language instruction. Output: a JSON list of robot primitives. A pure-Python symbolic simulator executes the plan and checks whether the goal holds. Training is SFT warm start, then GRPO with the simulator as the reward. Headline claim: higher success than the base model on procedurally generated scenes (including fresh, unseen ones), with fewer actions per successful plan and fewer output tokens. The writeup and a live demo go on a Hugging Face Space.

Judges will: rerun our eval command on base and fine-tuned models (3 seeds), generate fresh items from our generator, check train/eval contamination, run a general-capability check, read 100 random training rows, measure our efficiency claims, and retrain the top 5 from our recipe. Everything must run on the public Halo image, and every non-training step must finish within 30 minutes.

**Compute:** all GPU work (training, eval, data generation with local models, rendering) runs on **Modal**, using the public Halo image as the Modal container image. Modal is only the launcher. The judges run our code on their own nodes without Modal, so the core code must work without it (section 8).

## 1. Hard rules for the agent

1. **One task per session.** Do only the task you were assigned (IDs in section 6). Stop when its "Done when" check passes and report.
2. **Only touch your task's files.** Folder ownership is in section 2. Never edit another folder without asking.
3. **Never change the interfaces in section 3** or bump `SCHEMA_VERSION` without explicit human approval.
4. **Never reimplement simulator logic** outside `tabletop_sim/`. Reward, eval, data generation, replay and the Space all import `tabletop_sim`.
5. **Run `pytest -q` before saying a task is done**, and paste the summary line in your report.
6. **No secrets in code or commits.** Read keys from environment variables: `HF_TOKEN`, `OPENROUTER_API_KEY`, `NEBIUS_API_KEY`, `WHITECIRCLE_API_KEY`. If one is missing, stop and say so.
7. **Halo specifics:** do not invent Halo config keys, CLI flags or image contents. Use only what is in `docs/halo/`. If something you need is not there, stop and ask.
8. **No em dashes** in any prose, docs, cards or UI text.
9. **Determinism:** every random choice takes an explicit seed. Same seed means same output.
10. **Do not write the final writeup prose.** You may produce tables, figures and bullet notes for it. The humans write the text.
11. **Session logs are a competition deliverable.** At the end of each session, save the transcript to `trajectories/agent/<date>_<task-id>.md` (or `.jsonl`).
12. **Do not upload anything to the Hugging Face Hub or make anything public** unless the task says so. Hub repos stay private until the humans flip them.
13. **Modal stays at the edge.** Only files in `modal_app/` may `import modal`. Everything in `tabletop_sim/`, `plansmall/`, `training/` and `replay/` must run as a plain CLI on any machine with a GPU. Modal functions call those CLIs; they contain no project logic.
14. **Never launch a GPU job longer than 15 minutes or on more than 1 GPU** without human approval in the session. Smoke-test on the smallest setting first.

## 2. Repo layout and ownership

```
tabletop_sim/       api.py scene.py generator.py simulator.py planner.py render2d.py   (B)
plansmall/eval/     run.py metrics.py contamination.py                                 (B)
tests/              test_contract.py test_simulator.py test_planner.py test_reward.py  (B; A owns test_reward.py)
training/           data_gen/make_sft.py data_gen/paraphrase.py reward.py configs/     (A)
replay/             mujoco_scene.py execute_arm.py render_clips.py                     (A)
space/              app.py clips/ requirements.txt README.md                           (B)
modal_app/          common.py train.py evaluate.py datagen.py render.py                (A owns common.py and train.py; B owns evaluate.py)
docs/halo/          Halo docs and example configs (humans add these)
trajectories/       agent/ (session logs) grpo/ (rollout samples)
competition/        submission.yaml SUBMISSION.md                                      (humans)
pyproject.toml      package name: plansmall, python >= 3.10
```

`tabletop_sim` must have no heavy dependencies: standard library plus `numpy` at most. No GPU, no physics engine.

## 3. Interfaces (frozen, SCHEMA_VERSION = 1)

```python
# tabletop_sim/api.py
SCHEMA_VERSION = 1

@dataclass(frozen=True)
class Obj:
    name: str               # unique, "<color>_<kind>" plus "_2" etc. if repeated, e.g. "red_cube"
    kind: str               # "cube" | "cylinder" | "bowl" | "drawer"
    color: str              # one of COLORS
    region: str             # "left" | "center" | "right" | "shelf"
    on: str | None          # name of object it rests on; None = table surface
    inside: str | None      # name of bowl or drawer it is in; None otherwise
    is_open: bool = False   # drawers only

@dataclass(frozen=True)
class Scene:
    seed: int
    difficulty: str         # "easy" | "medium" | "hard" | "heldout"
    objects: tuple[Obj, ...]
    instruction: str
    goal: tuple[tuple, ...] # ("on", a, b) | ("in", a, container) | ("at", a, region) | ("open", drawer) | ("closed", drawer)
    def to_prompt(self) -> str: ...      # THE ONLY prompt format. Used by SFT data, GRPO and eval.
    def to_dict(self) -> dict: ...
    @staticmethod
    def from_dict(d: dict) -> "Scene": ...

@dataclass(frozen=True)
class Result:
    success: bool           # goal holds after the plan (False if any illegal action or unparseable)
    n_actions: int          # actions executed (up to and including the first illegal one)
    n_illegal: int          # 0 or 1 (execution stops at the first illegal action)
    parsed: bool            # output contained valid plan JSON matching the schema
    first_error: str | None # human-readable, e.g. "grasp blocked: green_cube is on red_cube"

def generate(seed: int, difficulty: str) -> Scene
def execute(scene: Scene, plan_text: str) -> Result      # plan_text = raw model output
def optimal_plan(scene: Scene) -> list[dict]             # shortest legal plan
```

### Plan output format (what the model must emit)

```json
{"plan": [{"op": "open", "obj": "drawer_1"}, {"op": "grasp", "obj": "red_cube"}, {"op": "place", "obj": "red_cube", "target": "drawer_1"}]}
```

`execute` must extract the first top-level JSON object from `plan_text` (models may add whitespace or a code fence). Anything else, including extra keys or unknown ops, means `parsed=False`.

### Primitives and preconditions

Execution stops at the first illegal action.

| Primitive | Arguments | Legal when | Effect |
| --- | --- | --- | --- |
| `move_to` | `region` | always | no effect on world state; counts as an action |
| `open` | `obj` (drawer) | gripper empty, drawer closed | drawer open |
| `close` | `obj` (drawer) | gripper empty, drawer open | drawer closed |
| `grasp` | `obj` | gripper empty; no object has `on == obj`; obj kind is not drawer or bowl; if `inside` is a drawer, that drawer is open | gripper holds obj; obj removed from surface |
| `place` | `obj`, `target` | gripper holds obj; target is a region name, OR a cube/cylinder with nothing on it, OR a bowl, OR an open drawer | obj placed on/in target, region updated to target's region |
| `push` | `obj`, `region` | gripper empty; nothing on obj; obj not inside anything; region adjacent (left-center, center-right, center-shelf) | obj region changes |

The goal is checked once, after the last action. Only the goal predicates matter; the gripper does not need to be empty.

### Difficulty levels

| Level | Objects | Goal conditions | Extras |
| --- | --- | --- | --- |
| easy | 3 to 4 | 1 | no stacks, no drawer |
| medium | 5 to 7 | 2 | at most one blocking stack or one closed drawer |
| hard | 8 to 10 | 3 to 4 | stacks 2 to 3 high, a closed drawer, same-color distractors |
| heldout | 11 to 12 | 3 to 4 | color-kind pairs never used in train; 6 instruction templates never used in train |

Constants: `COLORS = ["red","blue","green","yellow","purple","orange"]`. Reserve these color-kind pairs for heldout only: `("purple","cylinder")`, `("orange","cube")`, `("yellow","bowl")`.

### Seed ranges

| Use | Seeds |
| --- | --- |
| Training (SFT and GRPO) | 0 to 999,999 |
| Fixed eval set | 1,000,000 to 1,001,999 (500 each easy, medium, hard, heldout) |
| Fresh items (`--fresh`) | 2,000,000 and up |

## 4. Reward (used by GRPO)

```
r = success - 0.05 * max(0, extra_actions) - 0.5 * illegal - 1.0 * unparseable
```

- `success`: 1 if the goal holds at the end, else 0
- `extra_actions`: `n_actions - len(optimal_plan(scene))`
- `illegal`: 1 if any action broke a precondition, else 0
- `unparseable`: 1 if `parsed` is False, else 0

Coefficients live in `training/configs/reward.yaml` so they can be tuned without code changes.

## 5. Eval specification

Commands:

```bash
python -m plansmall.eval.run --model <hf_id_or_path> [--adapter <path>] --split test --seeds 0 1 2 [--out results/<tag>]
python -m plansmall.eval.run --model <hf_id_or_path> [--adapter <path>] --fresh --n 2000 --seed-offset 2000000 [--out results/<tag>]
```

On Modal the same command runs through `modal_app/evaluate.py` (section 8).

- Sampling: temperature 0.7, top_p 0.95, max_new_tokens 512, one sample per scene per seed. Same settings for base and fine-tuned.
- Batched generation with vLLM if it is in the Halo image, otherwise HF `generate` with batching.
- Metrics per split and difficulty, mean and std over seeds:

| Metric | Definition |
| --- | --- |
| success_rate | share of scenes with `success` |
| illegal_rate | share of plans with `n_illegal > 0` |
| efficiency_ratio | mean of `n_actions / len(optimal_plan)` over successful plans |
| tokens_per_plan | mean output tokens (model's tokenizer) |
| parse_rate | share with `parsed` |

- Output: `results/<model_tag>/metrics.json`, `results/<model_tag>/metrics.md`, `results/<model_tag>/samples.jsonl` (prompt, output, Result, seed).
- Must finish under 20 minutes for a 4B model on one GPU.

## 6. Task briefs

Each task: goal, files, done when. Do them in dependency order. Owner A = Kushaan (training), B = partner (environment, eval, Space). An agent can run either owner's tasks; the owner reviews the diff.

### M0. Modal scaffold (Dec 7, owner A, do first)
- Create `modal_app/common.py` per section 8 and a `hello` function that runs `nvidia-smi` and `python -c "import torch; print(torch.__version__)"` inside the Halo image on an L40S.
- Check that `/repo` contains the project and that writing a file to each volume and committing works.
- **Done when:** `modal run modal_app/common.py::hello` prints the GPU and torch version, and `modal volume ls plansmall-results` shows the test file. Stop and ask if `HALO_IMAGE` is not filled in.

### B1. Scaffold and stub (Dec 6)
- Create the repo layout, `pyproject.toml`, `tabletop_sim/api.py` with the dataclasses above, `to_prompt`, `to_dict`, `from_dict`.
- Stub `generate` that supports `easy` only, a stub `execute` that handles grasp and place, a stub `optimal_plan` via BFS.
- `tests/test_contract.py`: for 50 easy seeds, `execute(scene, json.dumps({"plan": optimal_plan(scene)}))` returns `success=True`.
- **Done when:** `pip install -e . && pytest -q` passes.

### B2. Full generator (Dec 6 to 7)
- `tabletop_sim/generator.py`: all kinds, colors, regions, goal types, all four difficulty levels per section 3.
- 30 instruction templates: 24 for train/easy/medium/hard, 6 only for heldout. Templates must cover all goal types and conjunctions ("and", "then", lists).
- Every generated scene must be solvable and its goal must not already hold at the start.
- **Done when:** 10,000 scenes across levels generate in under 10 s; a test asserts determinism (same seed, same scene) and solvability for 500 scenes per level; heldout pairs never appear in non-heldout scenes.

### B3. Simulator and verifier (Dec 6 to 7)
- `tabletop_sim/simulator.py`: full precondition table, `first_error` messages, JSON extraction rules.
- `tests/test_simulator.py`: at least 30 tests, including: grasp object under a stack, grasp while holding, place into closed drawer, place on an occupied cube, grasp a bowl, push non-adjacent, unknown op, extra JSON keys, plan inside a code fence, empty plan, plan that succeeds then adds a pointless `move_to`.
- **Done when:** all tests pass.

### B4. Optimal planner (Dec 7)
- `tabletop_sim/planner.py`: A* over symbolic states, heuristic = number of unmet goal conditions. Exclude `move_to` from search (never optimal).
- **Done when:** solves 100% of 500 hard and 500 heldout scenes, mean under 0.5 s per scene; `test_planner.py` checks optimality against brute-force BFS on 100 easy scenes.
- Then tag the commit `sim-v1`. After this, simulator changes are bug fixes only and must be announced.

### B5. Eval (Dec 8)
- `plansmall/eval/run.py`, `metrics.py` per section 5. Also write `data/eval/test.jsonl` (the 2,000 fixed scenes as `to_dict`).
- **Done when:** a full run on a small model (any 0.5B to 1B instruct model) completes and writes all three outputs; a test checks metrics on a hand-made samples file.

### B6. Contamination check (Dec 8)
- `plansmall/eval/contamination.py --train <jsonl> --eval <jsonl>`: canonical hash of (sorted objects, goal, normalized instruction) for exact matches; 13-gram overlap on instruction text for near-duplicates.
- **Done when:** report on the real SFT data vs eval set shows zero exact and zero near-duplicate matches; output saved to `results/contamination.md`.

### B7. Halo image dry run (Dec 8 to 9)
- `modal_app/evaluate.py` per section 8. Then, from a clean clone, run install, tests and the base-model eval twice: once through `modal run`, once as the plain `python -m` command inside the same Halo image (a Modal function that just shells into it is fine), to prove the judges' path does not depend on Modal.
- **Done when:** a `README` section lists both sets of commands and they work end to end in under 30 minutes excluding model download.

### B8. 2D renderer (Dec 9)
- `tabletop_sim/render2d.py`: `render_frames(scene, plan_text) -> list[PIL.Image]`, top-down view, regions as zones, objects as colored shapes with stacks offset, drawer shown open or closed, a red border on the frame with an illegal action, green check on success.
- **Done when:** produces a GIF for 5 scenes; a human looks at them.

### B9. Hugging Face Space (Dec 9 to 12)
- `space/app.py` (Gradio, ZeroGPU). Tabs:
  1. **Try it:** pick seed and difficulty or type an instruction over a generated scene; base and PlanSmall generate side by side; play the 2D replay; show action and token counts.
  2. **Results:** tables or plots from `results/*/metrics.json` (base vs fine-tuned, by difficulty).
  3. **Arm replay:** play precomputed MuJoCo clips from `space/clips/`.
  4. **Writeup:** renders `space/WRITEUP.md` (humans write it).
- Load base model once and apply the LoRA adapter; use `@spaces.GPU` for generation.
- **Done when:** runs locally with the SFT adapter; deployed privately to the Hub only when a human says so.

### B10. Cards (Dec 11 to 13)
- Draft model card and dataset cards (what, how made, which models generated data, license, link to writeup). Humans finalize.

### A1. Halo hello world (Dec 6)
- Using only `docs/halo/`, write `training/configs/sft_smoke.yaml` that runs about 50 SFT steps of LoRA on a tiny dataset, and `modal_app/train.py::sft` that runs it on Modal (section 8).
- **Done when:** `modal run modal_app/train.py::sft --config training/configs/sft_smoke.yaml` finishes, the adapter lands in `/ckpts`, loads, and generates text. Record both the Modal and the plain Halo command in `training/README.md`.

### A2. Base model selection (Dec 6 to 7, human decides)
- Run the eval on 200 medium scenes for 2 or 3 candidate base models (the humans pick candidates), in parallel with `run_eval_many` on Modal.
- **Done when:** a table of success, parse rate and tokens per model is in `results/model_selection.md`. The human picks a model with medium success roughly 20% to 50%.

### A3. SFT data (Dec 6 to 7)
- `training/data_gen/make_sft.py`: 5,000 scenes (2,000 easy, 3,000 medium) from training seeds; completion = `{"plan": optimal_plan(scene)}` as compact JSON; prompt = `scene.to_prompt()` wrapped in the chosen model's chat template.
- `training/data_gen/paraphrase.py`: for 40% of rows, a teacher model (via OpenRouter or Nebius) rewrites the instruction. Keep a rewrite only if a separate judge call, given the scene and the rewrite, returns the same goal tuples. Log teacher model, judge model and prompts in every row.
- Add 500 general instruction-following rows from a permissively licensed dataset (human approves which one).
- Columns: `prompt, completion, seed, difficulty, source (bfs|paraphrase|general), teacher_model, judge_model`.
- Run it through `modal_app/datagen.py::make_sft` (CPU only), writing to the `plansmall-data` volume.
- **Done when:** `/data/sft/train.jsonl` exists on the volume and a copy is pulled to `data/sft/`, a stats summary is printed, contamination check (B6) is clean. Do not upload to the Hub until told.

### A4. SFT run (Dec 7)
- `training/configs/sft.yaml` per Halo docs: LoRA, 1 to 2 epochs, fixed seed. Launch with `modal run --detach modal_app/train.py::sft` (human approves the launch).
- **Done when:** eval on 200 medium scenes shows parse rate at least 98% and success above base.

### A5. Reward function (Dec 7)
- `training/reward.py`: `reward(prompt_scene_dict, completion_text) -> float` using `execute` and `optimal_plan`, coefficients from `reward.yaml`. Cache `optimal_plan` per seed.
- `tests/test_reward.py`: 10 hand-written cases (optimal, one extra action, illegal, unparseable, partial goal, code fence).
- **Done when:** tests pass; signature matches what Halo's GRPO expects (check `docs/halo/`).

### A6. GRPO run 1 (Dec 8, human monitors)
- `training/configs/grpo_v1.yaml`: start from SFT adapter, medium scenes only, 8 samples per prompt, about 300 steps, per-token KL to the SFT policy.
- Launch with `modal run --detach modal_app/train.py::grpo` (human approves the launch). Checkpoints every 50 steps to `/ckpts/grpo_v1/`; restart resumes from the latest.
- Log every 20 steps: mean reward, success rate, share of groups with nonzero reward variance, mean length, KL.
- Save 200 rollout samples to `trajectories/grpo/`.
- **Done when:** run finishes and the log is saved. The human judges whether it is working (mean reward rising, at least 30% of groups with reward spread).

### A7. GRPO final (Dec 9 to 10, human decides coefficients)
- Curriculum: medium to hard. Same logging. Fixed seed recorded in `competition/submission.yaml`.
- **Done when:** final adapter beats SFT on hard and heldout success in the full eval, with efficiency ratio no worse.

### A8. Ablations and general check (Dec 10 to 11)
- Runs: SFT only; SFT+GRPO; GRPO without the efficiency term; SFT on teacher-generated plans vs BFS plans (if time). Train the extra runs as separate detached Modal jobs; evaluate all of them in one `run_eval_many` call.
- General check with lm-evaluation-harness on base vs final: one instruction-following, one knowledge, one math, one tool-use task (human picks).
- **Done when:** `results/ablations.md` and `results/general_check.md` exist.

### A9. MuJoCo arm replay (Dec 10 to 12, time box 1.5 days)
- Robot: SO-ARM100 from MuJoCo Menagerie (`trs_so_arm100`); fallback Franka Panda (`franka_emika_panda`).
- `replay/mujoco_scene.py`: build MJCF from a `Scene` (table, colored boxes and cylinders, a bowl, a drawer on a slide joint; fixed coordinates per region; stack heights from `on`).
- `replay/execute_arm.py`: each primitive becomes waypoints (above, descend, close, lift, move, descend, open) solved with damped least-squares IK. Grasp attaches the object with a weld equality constraint (no contact tuning). Illegal actions: stop and tint the frame red.
- `replay/render_clips.py`: offscreen `mujoco.Renderer` (EGL), mp4 at 30 fps; 10 scenes, base and fine-tuned plans each (plans read from eval `samples.jsonl`, so no model runs here). Run via `modal_app/render.py::render_clips` on a small GPU, write to `/results/clips/`, then pull into `space/clips/`.
- **Done when:** 20 clips exist and a human has watched them. If IK is not working by noon Dec 11, stop and report.

## 7. Things only humans do

- Choose the base model and track; choose reward coefficients; decide when a GRPO run is broken.
- Provide API keys, create the Modal secrets, fill in `HALO_IMAGE`, and set a spending limit in the Modal dashboard.
- Approve every training launch and any GPU job over 15 minutes.
- Review a random 100 training rows before submission.
- Write the writeup (`space/WRITEUP.md`) and the X post.
- Make Hub repos and the fork public; fill in `competition/submission.yaml` and `SUBMISSION.md`.

## 8. Compute on Modal

### Structure

```python
# modal_app/common.py  (the only shared Modal definitions)
import modal

HALO_IMAGE = "<public Halo image name from docs/halo/>"   # do not guess; humans fill this in

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .pip_install_from_pyproject("pyproject.toml")          # project deps not already in the Halo image
    .env({"HF_HOME": "/cache/hf", "MUJOCO_GL": "egl"})
    .add_local_dir(".", remote_path="/repo", ignore=["data/", "results/", ".git/", "trajectories/"])
)

app = modal.App("plansmall", image=image)

hf_cache   = modal.Volume.from_name("plansmall-hf-cache",   create_if_missing=True)  # model weights
data_vol   = modal.Volume.from_name("plansmall-data",       create_if_missing=True)  # SFT data, eval sets
ckpt_vol   = modal.Volume.from_name("plansmall-ckpts",      create_if_missing=True)  # adapters, GRPO logs
results_vol = modal.Volume.from_name("plansmall-results",   create_if_missing=True)  # eval outputs, clips

VOLUMES = {"/cache": hf_cache, "/data": data_vol, "/ckpts": ckpt_vol, "/results": results_vol}

secrets = [
    modal.Secret.from_name("huggingface"),   # HF_TOKEN
    modal.Secret.from_name("llm-apis"),      # OPENROUTER_API_KEY, NEBIUS_API_KEY
]
```

Each other file in `modal_app/` defines functions that `subprocess.run` the plain CLI inside `/repo`, then `commit()` the volumes they wrote to. Example:

```python
# modal_app/evaluate.py
import subprocess
from modal_app.common import app, VOLUMES, secrets, results_vol

@app.function(gpu="L40S", volumes=VOLUMES, secrets=secrets, timeout=60 * 40)
def run_eval(model: str, adapter: str = "", split: str = "test", seeds: str = "0 1 2", tag: str = "base"):
    cmd = f"python -m plansmall.eval.run --model {model} --split {split} --seeds {seeds} --out /results/{tag}"
    if adapter:
        cmd += f" --adapter /ckpts/{adapter}"
    subprocess.run(cmd, shell=True, check=True, cwd="/repo")
    results_vol.commit()

@app.local_entrypoint()
def main(model: str, adapter: str = "", tag: str = "base"):
    run_eval.remote(model, adapter, tag=tag)
```

### Functions to build

| File | Function | GPU | Timeout | Calls |
| --- | --- | --- | --- | --- |
| `evaluate.py` | `run_eval` | L40S | 40 min | `plansmall.eval.run` |
| `evaluate.py` | `run_eval_many` | L40S each | 40 min | `run_eval.map(...)` over models or seeds in parallel |
| `train.py` | `sft` | H100 | 3 h | Halo SFT command from `docs/halo/` with `training/configs/sft.yaml` |
| `train.py` | `grpo` | H100 | 6 h | Halo GRPO command with `training/configs/grpo_*.yaml`; checkpoints every 50 steps to `/ckpts` |
| `datagen.py` | `make_sft` | none (CPU) | 1 h | `training/data_gen/make_sft.py` and `paraphrase.py` (API calls, no GPU) |
| `render.py` | `render_clips` | T4 or L4 | 1 h | `replay/render_clips.py` with EGL |
| `evaluate.py` | `general_check` | L40S | 1 h | lm-evaluation-harness tasks the humans pick |

GPU choice: L40S for eval and inference (enough for a 4B model, cheaper), H100 for training. If Halo's docs require a specific GPU type for training, use that instead.

### Commands

```bash
modal secret create huggingface HF_TOKEN=...                 # humans run these once
modal secret create llm-apis OPENROUTER_API_KEY=... NEBIUS_API_KEY=...

modal run modal_app/evaluate.py --model <hf_id> --tag base
modal run --detach modal_app/train.py::sft --config training/configs/sft.yaml
modal run --detach modal_app/train.py::grpo --config training/configs/grpo_v1.yaml
modal volume get plansmall-results base/ ./results/base/     # pull outputs locally
```

Use `--detach` for any training run so it survives a closed laptop. Training functions must resume from the latest checkpoint in `/ckpts/<run_name>/` if restarted.

### Rules

- Results, adapters and data live on volumes, then get copied into the repo (`results/`, small files only) or to the Hub (adapters, datasets) when a task says so.
- Every training run writes `run_config.json` (config, seed, git commit, Halo image name, GPU type) next to its checkpoints. The retrain step of the judging needs this.
- The judges' path must not need Modal: `README.md` documents both `modal run ...` and the plain `python -m ...` command for each step.

## 9. Report format at the end of every task

```
Task: <ID>
Files changed: <list>
Tests: <pytest summary line>
Done-when check: <pass/fail + evidence>
Open issues / questions: <list or "none">
Trajectory saved to: trajectories/agent/<file>
```
