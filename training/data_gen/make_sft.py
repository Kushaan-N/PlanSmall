"""Build the SFT dataset.

python -m training.data_gen.make_sft --out data/sft/train.jsonl [--no-paraphrase] [--n-general 500]

Rows:
- bfs: 2,000 easy (seeds 0..1999) + 3,000 medium (seeds 2000..4999) training scenes; completion is the
  optimal plan as compact JSON.
- paraphrase: a seeded 40% of those rows get a teacher rewrite of the instruction, kept only when a separate
  judge recovers the same goal tuples (training/data_gen/paraphrase.py). Rejected rewrites stay `bfs`.
- general: 500 rows from allenai/tulu-3-sft-personas-instruction-following (ODC-BY), seeded sample,
  single-turn, at most 6,000 characters.

Columns: messages (Halo conversation_field), prompt (user turn wrapped in the model's chat template),
completion, seed, difficulty, source, teacher_model, judge_model, paraphrase_log (JSON text), scene_json.
GRPO seeds start at 100,000, so SFT and GRPO scenes never overlap.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
from collections import Counter
from pathlib import Path

from tabletop_sim.api import Scene, generate, optimal_plan
from plansmall.eval.contamination import canonical_hash, load_jsonl

from .paraphrase import JUDGE_MODEL, TEACHER_MODEL, paraphrase_many

SEED = 20261207
GENERAL_DATASET = "allenai/tulu-3-sft-personas-instruction-following"


def plan_text(scene: Scene) -> str:
    return json.dumps({"plan": optimal_plan(scene)}, separators=(",", ":"))


def sft_scenes(n_easy: int, n_medium: int) -> list[Scene]:
    return ([generate(s, "easy") for s in range(n_easy)] +
            [generate(n_easy + s, "medium") for s in range(n_medium)])


def wrap(tokenizer, user: str) -> str:
    if tokenizer is None:
        return user
    msgs = [{"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def scene_row(scene: Scene, tokenizer, source="bfs", log=None) -> dict:
    user, completion = scene.to_prompt(), plan_text(scene)
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": completion}],
        "prompt": wrap(tokenizer, user), "completion": completion,
        "seed": scene.seed, "difficulty": scene.difficulty, "source": source,
        "teacher_model": (log or {}).get("teacher_model", "") if source == "paraphrase" else "",
        "judge_model": (log or {}).get("judge_model", "") if source == "paraphrase" else "",
        "paraphrase_log": json.dumps(log) if log else "",
        "scene_json": json.dumps(scene.to_dict()),
    }


def general_rows(n: int, tokenizer, max_chars: int = 6000) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(GENERAL_DATASET, split="train")
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    out = []
    for i in idx:
        r = ds[i]
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        if [m["role"] for m in msgs] != ["user", "assistant"] or sum(len(m["content"]) for m in msgs) > max_chars:
            continue
        out.append({
            "messages": msgs, "prompt": wrap(tokenizer, msgs[0]["content"]), "completion": msgs[1]["content"],
            "seed": -1, "difficulty": "", "source": "general", "teacher_model": "", "judge_model": "",
            "paraphrase_log": json.dumps({"dataset": GENERAL_DATASET, "id": r["id"], "license": "odc-by"}),
            "scene_json": "",
        })
        if len(out) == n:
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/sft/train.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="tokenizer for the `prompt` column")
    ap.add_argument("--n-easy", type=int, default=2000)
    ap.add_argument("--n-medium", type=int, default=3000)
    ap.add_argument("--paraphrase-frac", type=float, default=0.4)
    ap.add_argument("--no-paraphrase", action="store_true")
    ap.add_argument("--provider", default="openrouter", choices=["openrouter", "nebius"])
    ap.add_argument("--teacher", default=TEACHER_MODEL)
    ap.add_argument("--judge", default=JUDGE_MODEL)
    ap.add_argument("--cache", default=None, help="API cache JSONL (default: <out dir>/paraphrase_cache.jsonl)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-general", type=int, default=500)
    ap.add_argument("--eval", default="data/eval/test.jsonl", help="eval set; exact matches are dropped")
    ap.add_argument("--no-tokenizer", action="store_true", help="leave `prompt` unwrapped (tests)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = None
    if not a.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)

    scenes = sft_scenes(a.n_easy, a.n_medium)
    if Path(a.eval).exists():
        eval_dicts = load_jsonl(a.eval)
    else:  # e.g. inside a container without data/: the fixed eval set is regenerated from its seeds
        from plansmall.eval.run import test_scenes
        eval_dicts = [s.to_dict() for s in test_scenes()]
    eval_hashes = {canonical_hash(e) for e in eval_dicts}
    n0 = len(scenes)
    scenes = [s for s in scenes if canonical_hash(s.to_dict()) not in eval_hashes]
    print(f"[sft] {n0} scenes, dropped {n0 - len(scenes)} exact eval matches", flush=True)

    logs: dict[int, dict] = {}
    if not a.no_paraphrase and a.paraphrase_frac > 0:
        pick = sorted(random.Random(SEED).sample(range(len(scenes)), round(a.paraphrase_frac * len(scenes))))
        cache = a.cache or str(out.parent / "paraphrase_cache.jsonl")
        print(f"[sft] paraphrasing {len(pick)} instructions via {a.provider} "
              f"(teacher {a.teacher}, judge {a.judge}), cache {cache}", flush=True)
        res = paraphrase_many([scenes[i] for i in pick], a.provider, cache, a.workers, a.teacher, a.judge)
        logs = dict(zip(pick, res))

    rows = []
    for i, s in enumerate(scenes):
        log = logs.get(i)
        if log and log["accepted"]:
            s2 = dataclasses.replace(s, instruction=log["instruction"])
            new_hash = canonical_hash(s2.to_dict())
            if new_hash in eval_hashes:
                log = {**log, "accepted": False, "reason": "rewrite matches an eval scene"}
            else:
                rows.append(scene_row(s2, tok, "paraphrase", log))
                continue
        rows.append(scene_row(s, tok, "bfs", log))
    if a.n_general:
        rows += general_rows(a.n_general, tok)

    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    src = Counter(r["source"] for r in rows)
    diff = Counter((r["difficulty"] or "general", r["source"]) for r in rows)
    reasons = Counter((lg["reason"] or "").split(":")[0] for lg in logs.values())
    plan_len = Counter(len(json.loads(r["completion"])["plan"]) for r in rows if r["source"] != "general")
    print(f"[sft] wrote {len(rows)} rows to {out}")
    print(f"[sft] by source: {dict(src)}")
    print(f"[sft] by difficulty/source: {dict(sorted(diff.items()))}")
    if logs:
        acc = sum(lg["accepted"] for lg in logs.values())
        print(f"[sft] paraphrase accepted {acc}/{len(logs)} ({acc / len(logs):.1%}); outcomes: {dict(reasons)}")
    print(f"[sft] optimal plan length histogram: {dict(sorted(plan_len.items()))}")


if __name__ == "__main__":
    main()
