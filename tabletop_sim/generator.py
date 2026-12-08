"""Procedural scene generator.

Scenes are solvable by construction: every goal condition has a distinct subject, "on"
targets are never subjects of other "on" goals (no cycles), and two "on" goals never share a
target. Tables have unlimited space and drawers can always be opened, so any such goal set is
reachable. tests/test_planner.py checks this with the optimal planner.
"""
from __future__ import annotations

import random

from .scene import (
    BLOCK_KINDS,
    COLORS,
    HELDOUT_PAIRS,
    REGIONS,
    Obj,
    Scene,
)

LEVELS = {
    "easy": {"n": (3, 4), "k": (1, 1)},
    "medium": {"n": (5, 7), "k": (2, 2)},
    "hard": {"n": (8, 10), "k": (3, 4)},
    "heldout": {"n": (11, 12), "k": (3, 4)},
}

_ALL_PAIRS = [(c, k) for c in COLORS for k in ("cube", "cylinder", "bowl")]
TRAIN_PAIRS = [p for p in _ALL_PAIRS if p not in HELDOUT_PAIRS]
HELDOUT_ONLY = sorted(HELDOUT_PAIRS)
DRAWER_COLORS = COLORS  # ("<color>", "drawer") is never reserved

# ---- instruction templates ---------------------------------------------------------------
# A template = clause style (how one goal condition is phrased) + frame (how clauses join).
# 4 train styles x 6 train frames = 24 train templates; 6 heldout-only templates below.
CLAUSE_STYLES = {
    "A": {"on": "put the {a} on the {b}", "in": "put the {a} in the {c}", "at": "move the {a} to {r}",
          "open": "open the {d}", "closed": "close the {d}", "region": "the {x} region"},
    "B": {"on": "stack the {a} on top of the {b}", "in": "place the {a} inside the {c}",
          "at": "bring the {a} over to {r}", "open": "pull the {d} open", "closed": "shut the {d}",
          "region": "the {x} side"},
    "C": {"on": "set the {a} onto the {b}", "in": "drop the {a} into the {c}", "at": "relocate the {a} to {r}",
          "open": "make sure the {d} is open", "closed": "make sure the {d} ends up closed",
          "region": "the {x} area"},
    "D": {"on": "get the {a} on the {b}", "in": "get the {a} into the {c}", "at": "get the {a} to {r}",
          "open": "get the {d} open", "closed": "get the {d} closed", "region": "the {x} zone"},
    # heldout-only styles
    "E": {"on": "the {a} rests on the {b}", "in": "the {a} is inside the {c}", "at": "the {a} sits in {r}",
          "open": "the {d} is left open", "closed": "the {d} is shut", "region": "the {x} part of the table"},
    "F": {"on": "pile the {a} atop the {b}", "in": "deposit the {a} within the {c}",
          "at": "transfer the {a} to {r}", "open": "slide the {d} open", "closed": "slide the {d} shut",
          "region": "the {x} section"},
}


def _join_and(cs):
    if len(cs) == 1:
        return cs[0]
    return ", ".join(cs[:-1]) + " and " + cs[-1]


def _cap(s):
    return s[0].upper() + s[1:]


FRAMES = {
    "and": lambda cs: _cap(_join_and(cs)) + ".",
    "then": lambda cs: _cap(", then ".join(cs)) + ".",
    "semicolon": lambda cs: "Please do the following: " + "; ".join(cs) + ".",
    "first_next": lambda cs: " ".join(
        _cap(("First " if i == 0 and len(cs) > 1 else "Finally " if i == len(cs) - 1 and len(cs) > 1 else
              "Next " if len(cs) > 1 else "") + c) + "." for i, c in enumerate(cs)),
    "need": lambda cs: "I need you to " + _join_and(cs) + ".",
    "canyou": lambda cs: "Can you " + _join_and(cs) + "?",
    # heldout-only frames
    "numbered": lambda cs: "Steps: " + " ".join(f"({i + 1}) {c}." for i, c in enumerate(cs)),
    "when_done": lambda cs: "When you are done, " + _join_and(cs) + ".",
    "goal_state": lambda cs: "Target state: " + "; ".join(cs) + ".",
    "before_stop": lambda cs: "Before you stop, " + _join_and(cs) + ".",
    "kindly": lambda cs: "Kindly " + " as well as ".join(cs) + ".",
}

TRAIN_TEMPLATES = [(s, f) for s in "ABCD" for f in ("and", "then", "semicolon", "first_next", "need", "canyou")]
HELDOUT_TEMPLATES = [("E", "when_done"), ("E", "goal_state"), ("E", "numbered"),
                     ("F", "numbered"), ("F", "before_stop"), ("F", "kindly")]
assert len(TRAIN_TEMPLATES) == 24 and len(HELDOUT_TEMPLATES) == 6


def _ref(name: str) -> str:
    return name.replace("_", " ")


def render_instruction(goal, template) -> str:
    style, frame = template
    S = CLAUSE_STYLES[style]
    clauses = []
    for g in goal:
        p = g[0]
        if p == "on":
            clauses.append(S["on"].format(a=_ref(g[1]), b=_ref(g[2])))
        elif p == "in":
            clauses.append(S["in"].format(a=_ref(g[1]), c=_ref(g[2])))
        elif p == "at":
            r = "the shelf" if g[2] == "shelf" else S["region"].format(x=g[2])
            clauses.append(S["at"].format(a=_ref(g[1]), r=r))
        elif p == "open":
            clauses.append(S["open"].format(d=_ref(g[1])))
        elif p == "closed":
            clauses.append(S["closed"].format(d=_ref(g[1])))
    return FRAMES[frame](clauses)


# ---- generation -------------------------------------------------------------------------
def _pick_pairs(rng, kinds, difficulty):
    pairs = []
    for k in kinds:
        if k == "drawer":
            pairs.append((rng.choice(DRAWER_COLORS), "drawer"))
            continue
        pool = TRAIN_PAIRS if difficulty != "heldout" else _ALL_PAIRS
        pairs.append(rng.choice([p for p in pool if p[1] == k]))
    if difficulty == "heldout" and not any(p in HELDOUT_PAIRS for p in pairs):
        idx = [i for i, p in enumerate(pairs) if p[1] != "drawer"]
        i = rng.choice(idx)
        pairs[i] = rng.choice([p for p in HELDOUT_ONLY if p[1] == pairs[i][1]])
    if difficulty in ("hard", "heldout"):
        colors = [p[0] for p in pairs]
        if len(set(colors)) == len(colors):  # force a same-color distractor
            i, j = rng.sample([i for i, p in enumerate(pairs) if p[1] != "drawer"], 2)
            pairs[j] = (pairs[i][0], pairs[j][1])
            if difficulty != "heldout" and pairs[j] in HELDOUT_PAIRS:
                pairs[j] = (pairs[i][0], "cube" if pairs[j][1] == "cylinder" else "cylinder") \
                    if pairs[j][1] in BLOCK_KINDS else pairs[i]
    return pairs


def _name_objects(pairs):
    seen: dict[tuple, int] = {}
    names = []
    for c, k in pairs:
        seen[(c, k)] = seen.get((c, k), 0) + 1
        n = seen[(c, k)]
        names.append(f"{c}_{k}" if n == 1 else f"{c}_{k}_{n}")
    return names


class _Ctx:
    def __init__(self, rng, names, kinds, colors):
        self.rng = rng
        self.names, self.kinds, self.colors = names, kinds, colors
        self.region = {}
        self.on = {n: None for n in names}
        self.inside = {n: None for n in names}
        self.is_open = {n: False for n in names}
        self.blocks = [n for n, k in zip(names, kinds) if k in BLOCK_KINDS]
        self.bowls = [n for n, k in zip(names, kinds) if k == "bowl"]
        self.drawers = [n for n, k in zip(names, kinds) if k == "drawer"]
        self.subjects: set[str] = set()
        self.on_targets: set[str] = set()
        self.on_subjects: set[str] = set()
        self.goals: list[tuple] = []

    def above(self, n):
        out, cur = [], n
        while True:
            nxt = next((m for m in self.names if self.on[m] == cur), None)
            if nxt is None:
                return out
            out.append(nxt)
            cur = nxt

    def holds(self, g):
        p = g[0]
        if p == "on":
            return self.on[g[1]] == g[2]
        if p == "in":
            return self.inside[g[1]] == g[2]
        if p == "at":
            return self.region[g[1]] == g[2]
        if p == "open":
            return self.is_open[g[1]]
        return not self.is_open[g[1]]

    def add_goal_for(self, s, allow=("on", "in", "at"), easy=False):
        """Try to add one goal with subject block s. Returns True on success."""
        rng = self.rng
        if s in self.subjects:
            return False
        opts = []
        if "on" in allow and s not in self.on_targets:
            ts = [t for t in self.blocks if t != s and t not in self.on_subjects and t not in self.on_targets
                  and self.on[s] != t]
            if ts:
                opts.append(("on", ts))
        if "in" in allow:
            cs = [c for c in self.bowls + ([] if easy else self.drawers) if self.inside[s] != c]
            if cs:
                opts.append(("in", cs))
        if "at" in allow:
            rs = [r for r in REGIONS if r != self.region[s]]
            opts.append(("at", rs))
        if not opts:
            return False
        p, cands = rng.choice(opts)
        t = rng.choice(cands)
        g = (p, s, t)
        if self.holds(g):
            return False
        self.goals.append(g)
        self.subjects.add(s)
        if p == "on":
            self.on_subjects.add(s)
            self.on_targets.add(t)
        return True

    def add_in_goal(self, s, c):
        if s in self.subjects or self.inside[s] == c:
            return False
        self.goals.append(("in", s, c))
        self.subjects.add(s)
        return True

    def add_on_target_goal(self, t):
        """Goal that puts some free block on target t (t has a blocker or is otherwise busy)."""
        if t in self.on_subjects or t in self.on_targets:
            return False
        cands = [s for s in self.blocks if s != t and s not in self.subjects and s not in self.on_targets
                 and self.on[s] != t and t not in self.above(s)]
        if not cands:
            return False
        s = self.rng.choice(cands)
        self.goals.append(("on", s, t))
        self.subjects.add(s)
        self.on_subjects.add(s)
        self.on_targets.add(t)
        return True


def generate(seed: int, difficulty: str) -> Scene:
    if difficulty not in LEVELS:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    rng = random.Random(f"plansmall-v1:{difficulty}:{seed}")
    spec = LEVELS[difficulty]
    n = rng.randint(*spec["n"])
    k_goals = rng.randint(*spec["k"])

    mode = "plain"
    if difficulty == "medium":
        mode = rng.choice(["plain", "stack", "drawer"])
    elif difficulty in ("hard", "heldout"):
        mode = "full"
    has_drawer = mode in ("drawer", "full")
    n_bowls = rng.randint(1, 2) if mode == "full" else rng.randint(0, 1)
    n_blocks = n - n_bowls - int(has_drawer)
    kinds = ["drawer"] * int(has_drawer) + ["bowl"] * n_bowls + [rng.choice(BLOCK_KINDS) for _ in range(n_blocks)]
    pairs = _pick_pairs(rng, kinds, difficulty)
    names = _name_objects(pairs)
    ctx = _Ctx(rng, names, [p[1] for p in pairs], [p[0] for p in pairs])

    # containers
    for d in ctx.drawers:
        ctx.region[d] = rng.choice(REGIONS)
    for b in ctx.bowls:
        ctx.region[b] = rng.choice(REGIONS)

    # blocks
    free = list(ctx.blocks)
    rng.shuffle(free)
    stacks: list[list[str]] = []
    drawer_items: list[str] = []
    if mode == "stack":
        stacks.append([free.pop(), free.pop()])
    elif mode == "drawer":
        drawer_items = [free.pop() for _ in range(rng.randint(0, 1))]
    elif mode == "full":
        n_stacks = rng.randint(1, 2)
        for _ in range(n_stacks):
            h = rng.randint(2, 3)
            if len(free) - h < 3:
                h = 2
            if len(free) - h < 3:
                break
            stacks.append([free.pop() for _ in range(h)])
        drawer_items = [free.pop() for _ in range(rng.randint(1, 2))]
    for st in stacks:
        r = rng.choice(REGIONS)
        for j, b in enumerate(st):
            ctx.region[b] = r
            ctx.on[b] = st[j - 1] if j > 0 else None
    for b in drawer_items:
        d = ctx.drawers[0]
        ctx.region[b], ctx.inside[b] = ctx.region[d], d
    for b in free:
        if ctx.bowls and rng.random() < 0.3:
            c = rng.choice(ctx.bowls)
            ctx.region[b], ctx.inside[b] = ctx.region[c], c
        else:
            ctx.region[b] = rng.choice(REGIONS)

    # ---- goals --------------------------------------------------------------------------
    easy = difficulty == "easy"
    heldout_objs = [nm for nm, p in zip(names, pairs) if p in HELDOUT_PAIRS and p[1] in BLOCK_KINDS]
    want_closed = False

    def try_n(fn, tries=20):
        for _ in range(tries):
            if fn():
                return True
        return False

    if mode == "stack" and rng.random() < 0.85:
        bottom = stacks[0][0]
        if rng.random() < 0.6:
            try_n(lambda: ctx.add_goal_for(bottom))
        else:
            ctx.add_on_target_goal(bottom)
    elif mode == "drawer" and rng.random() < 0.85:
        d = ctx.drawers[0]
        if drawer_items and rng.random() < 0.6:
            try_n(lambda: ctx.add_goal_for(drawer_items[0], allow=("on", "at", "in")))
        else:
            ctx.add_in_goal(rng.choice([b for b in ctx.blocks if b not in drawer_items]), d)
    elif mode == "full":
        if difficulty == "heldout" and heldout_objs:
            try_n(lambda: ctx.add_goal_for(rng.choice(heldout_objs)))
        st = rng.choice(stacks) if stacks else None
        if st and len(ctx.goals) < k_goals:
            under = rng.choice(st[:-1])
            if rng.random() < 0.6:
                try_n(lambda: ctx.add_goal_for(under))
            else:
                ctx.add_on_target_goal(under)
        d = ctx.drawers[0]
        if len(ctx.goals) < k_goals:
            if rng.random() < 0.5:
                try_n(lambda: ctx.add_goal_for(rng.choice(drawer_items)))
            else:
                outside = [b for b in ctx.blocks if ctx.inside[b] != d and b not in ctx.subjects]
                if outside:
                    ctx.add_in_goal(rng.choice(outside), d)
        want_closed = rng.random() < 0.5

    # fill remaining goals
    guard = 0
    while len(ctx.goals) < k_goals and guard < 200:
        guard += 1
        # closed-drawer goal only makes sense if the plan must open the drawer
        if want_closed and len(ctx.goals) == k_goals - 1 and ctx.drawers:
            d = ctx.drawers[0]
            needs_open = any((g[0] == "in" and g[2] == d) or ctx.inside[g[1]] == d
                             for g in ctx.goals if g[0] in ("on", "in", "at"))
            if needs_open and d not in ctx.subjects:
                ctx.goals.append(("closed", d))
                ctx.subjects.add(d)
                continue
        if ctx.drawers and not easy and rng.random() < 0.08 and ctx.drawers[0] not in ctx.subjects \
                and not ctx.is_open[ctx.drawers[0]]:
            ctx.goals.append(("open", ctx.drawers[0]))
            ctx.subjects.add(ctx.drawers[0])
            continue
        cands = [b for b in ctx.blocks if b not in ctx.subjects]
        if not cands:
            break
        ctx.add_goal_for(rng.choice(cands), easy=easy)
    if len(ctx.goals) < k_goals:  # pragma: no cover - extremely unlikely
        _retry(seed, difficulty)

    # canonical order: open first, closed last, otherwise as sampled
    order = {"open": 0, "on": 1, "in": 1, "at": 1, "closed": 2}
    goal = tuple(sorted(ctx.goals, key=lambda g: order[g[0]]))
    assert not all(ctx.holds(g) for g in goal)

    template = rng.choice(HELDOUT_TEMPLATES if difficulty == "heldout" else TRAIN_TEMPLATES)
    instruction = render_instruction(goal, template)

    objects = tuple(
        Obj(name=nm, kind=k, color=c, region=ctx.region[nm], on=ctx.on[nm], inside=ctx.inside[nm],
            is_open=ctx.is_open[nm])
        for nm, (c, k) in zip(names, pairs)
    )
    return Scene(seed=seed, difficulty=difficulty, objects=objects, instruction=instruction, goal=goal)


def _retry(seed, difficulty):
    raise RuntimeError(f"could not sample goals for seed={seed} {difficulty}")
