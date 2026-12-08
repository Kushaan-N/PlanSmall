"""Eval metrics. Input: sample rows as written to samples.jsonl."""
from __future__ import annotations

import math
from collections import defaultdict

METRICS = ["success_rate", "illegal_rate", "efficiency_ratio", "tokens_per_plan", "parse_rate"]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return 0.0 if xs else None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def metrics_for(rows) -> dict:
    """Metrics for one group of rows (one sampling seed, one difficulty)."""
    n = len(rows)
    succ = [r for r in rows if r["result"]["success"]]
    return {
        "success_rate": len(succ) / n if n else None,
        "illegal_rate": sum(r["result"]["n_illegal"] > 0 for r in rows) / n if n else None,
        "efficiency_ratio": _mean([r["result"]["n_actions"] / r["opt_len"] for r in succ if r["opt_len"] > 0]),
        "tokens_per_plan": _mean([r["n_tokens"] for r in rows]),
        "parse_rate": sum(r["result"]["parsed"] for r in rows) / n if n else None,
        "n": n,
    }


def aggregate(rows) -> dict:
    """{group: {metric: {"mean", "std", "per_seed"}}} for each difficulty and "all"."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["difficulty"]][r["seed"]].append(r)
        by["all"][r["seed"]].append(r)
    out = {}
    for group, seeds in by.items():
        per_seed = {s: metrics_for(rs) for s, rs in sorted(seeds.items())}
        g = {}
        for m in METRICS:
            vals = [per_seed[s][m] for s in per_seed]
            present = [v for v in vals if v is not None]
            g[m] = {"mean": _mean(present), "std": _std(present), "per_seed": vals}
        g["n_scenes_per_seed"] = max(v["n"] for v in per_seed.values())
        g["seeds"] = list(per_seed)
        out[group] = g
    order = ["easy", "medium", "hard", "heldout", "all"]
    return {k: out[k] for k in sorted(out, key=lambda k: order.index(k) if k in order else 99)}


def _fmt(m):
    if m["mean"] is None:
        return "n/a"
    if m["mean"] > 5:  # token counts
        return f"{m['mean']:.1f} ± {m['std']:.1f}"
    return f"{m['mean']:.3f} ± {m['std']:.3f}"


def to_markdown(agg: dict, title: str = "") -> str:
    lines = [f"# {title}", ""] if title else []
    lines.append("| group | n/seed | " + " | ".join(METRICS) + " |")
    lines.append("|" + "---|" * (len(METRICS) + 2))
    for group, g in agg.items():
        lines.append(f"| {group} | {g['n_scenes_per_seed']} | " + " | ".join(_fmt(g[m]) for m in METRICS) + " |")
    lines.append("")
    lines.append("Mean ± std over sampling seeds. efficiency_ratio = n_actions / optimal length, successful plans only.")
    return "\n".join(lines) + "\n"
