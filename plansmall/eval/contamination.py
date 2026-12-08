"""Train/eval contamination check.

python -m plansmall.eval.contamination --train data/sft/train.jsonl --eval data/eval/test.jsonl \
    [--out results/contamination.md]

Exact match: canonical hash of (sorted objects, sorted goal, normalized instruction).
Near-duplicate: a train row shares at least one instruction 13-gram with an eval row AND describes the
same object layout (same sorted objects). Instructions are rendered from a small set of templates, so
two different scenes routinely share a 13-gram ("i need you to put the red cube on the blue ...") and
that alone is not contamination; we report those counts too, for transparency.

Train rows: any JSONL row with a `scene_json` field (a Scene.to_dict as JSON text) or scene fields at top
level. Rows without a scene (general instruction-following rows) are checked by n-gram only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

N = 13
_WORD = re.compile(r"[a-z0-9_]+")


def normalize(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = normalize(text).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _objs_key(d: dict) -> str:
    objs = sorted(json.dumps(o, sort_keys=True) for o in d["objects"])
    return json.dumps(objs)


def canonical_hash(d: dict) -> str:
    """d is a Scene.to_dict()."""
    goal = sorted(json.dumps(list(g)) for g in d["goal"])
    key = json.dumps([_objs_key(d), goal, normalize(d["instruction"])])
    return hashlib.sha256(key.encode()).hexdigest()


def layout_hash(d: dict) -> str:
    return hashlib.sha256(_objs_key(d).encode()).hexdigest()


def scene_of(row: dict) -> dict | None:
    if row.get("scene_json"):
        return json.loads(row["scene_json"])
    if "objects" in row and "instruction" in row and "goal" in row:
        return row
    return None


def _text_of(row: dict) -> str:
    """Free text of a non-scene row (general rows), for the n-gram check."""
    msgs = row.get("messages") or []
    return " ".join(m.get("content", "") for m in msgs if m.get("role") == "user")


def load_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def check(train_rows: list[dict], eval_scenes: list[dict]) -> dict:
    eval_exact = {canonical_hash(e) for e in eval_scenes}
    eval_layout: dict[str, list[int]] = {}
    gram_index: dict[tuple, set[int]] = {}
    for i, e in enumerate(eval_scenes):
        eval_layout.setdefault(layout_hash(e), []).append(i)
        for g in ngrams(e["instruction"]):
            gram_index.setdefault(g, set()).add(i)

    exact, near, layout_only, gram_only, n_scene, n_text = [], [], [], [], 0, 0
    for k, row in enumerate(train_rows):
        s = scene_of(row)
        if s is None:
            n_text += 1
            hits = set()
            for g in ngrams(_text_of(row)):
                hits |= gram_index.get(g, set())
            if hits:
                near.append({"train_row": k, "eval_idx": sorted(hits)[:5], "kind": "general-text 13-gram"})
            continue
        n_scene += 1
        if canonical_hash(s) in eval_exact:
            exact.append({"train_row": k, "seed": s.get("seed"), "difficulty": s.get("difficulty")})
            continue
        gram_hits = set()
        for g in ngrams(s["instruction"]):
            gram_hits |= gram_index.get(g, set())
        same_layout = set(eval_layout.get(layout_hash(s), []))
        both = gram_hits & same_layout
        if both:
            near.append({"train_row": k, "seed": s.get("seed"), "eval_idx": sorted(both)[:5],
                         "kind": "same layout + shared 13-gram"})
        elif same_layout:
            layout_only.append(k)
        elif gram_hits:
            gram_only.append(k)
    return {"n_train": len(train_rows), "n_train_scene_rows": n_scene, "n_train_text_rows": n_text,
            "n_eval": len(eval_scenes), "exact": exact, "near": near,
            "n_same_layout_only": len(layout_only), "n_shared_13gram_only": len(gram_only)}


def to_markdown(rep: dict, train_path: str, eval_path: str) -> str:
    lines = [
        "# Contamination check", "",
        f"- train: `{train_path}` ({rep['n_train']} rows: {rep['n_train_scene_rows']} scene rows, "
        f"{rep['n_train_text_rows']} general rows)",
        f"- eval: `{eval_path}` ({rep['n_eval']} scenes)", "",
        "| check | matches |", "|---|---|",
        f"| exact (objects + goal + normalized instruction) | {len(rep['exact'])} |",
        f"| near-duplicate (same object layout + shared instruction {N}-gram; general rows: any {N}-gram) "
        f"| {len(rep['near'])} |",
        f"| same object layout only (different goal or wording; informational) | {rep['n_same_layout_only']} |",
        f"| shared instruction {N}-gram only (different scene; template overlap, informational) "
        f"| {rep['n_shared_13gram_only']} |", "",
    ]
    for name in ("exact", "near"):
        if rep[name]:
            lines += [f"First {name} matches:", "", "```"] + [json.dumps(x) for x in rep[name][:20]] + ["```", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", default="data/eval/test.jsonl")
    ap.add_argument("--out", default="results/contamination.md")
    a = ap.parse_args(argv)
    rep = check(load_jsonl(a.train), load_jsonl(a.eval))
    md = to_markdown(rep, a.train, a.eval)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)
    return 0 if not rep["exact"] and not rep["near"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
