"""Symbolic simulator and plan verifier.

World state is a compact immutable tuple so the planner can hash it:
    state = (held, objs)
    held  = index of the held object, or -1
    objs  = tuple of per-object (region, on, inside, is_open); on/inside are indices or -1

`apply` is the single source of truth for primitive semantics. The planner uses it too.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .scene import ADJACENT, BLOCK_KINDS, REGIONS, Scene

OPS = {
    "move_to": ("region",),
    "open": ("obj",),
    "close": ("obj",),
    "grasp": ("obj",),
    "place": ("obj", "target"),
    "push": ("obj", "region"),
}
_REGION_SET = frozenset(REGIONS)


@dataclass(frozen=True)
class Result:
    success: bool
    n_actions: int
    n_illegal: int
    parsed: bool
    first_error: str | None


class Domain:
    """Static (non-changing) information about a scene, plus the goal in index form."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.names = [o.name for o in scene.objects]
        self.kinds = [o.kind for o in scene.objects]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.n = len(self.names)
        self.blocks = [i for i, k in enumerate(self.kinds) if k in BLOCK_KINDS]
        self.bowls = [i for i, k in enumerate(self.kinds) if k == "bowl"]
        self.drawers = [i for i, k in enumerate(self.kinds) if k == "drawer"]
        self.goal = [self._goal_to_idx(g) for g in scene.goal]

    def _goal_to_idx(self, g):
        p = g[0]
        if p in ("on", "in"):
            return (p, self.idx[g[1]], self.idx[g[2]])
        if p == "at":
            return (p, self.idx[g[1]], g[2])
        return (p, self.idx[g[1]])

    def initial_state(self):
        objs = []
        for o in self.scene.objects:
            on = self.idx[o.on] if o.on is not None else -1
            inside = self.idx[o.inside] if o.inside is not None else -1
            objs.append((o.region, on, inside, bool(o.is_open)))
        return (-1, tuple(objs))

    # ---- predicates -------------------------------------------------------------------
    def holds(self, state, g) -> bool:
        held, objs = state
        p = g[0]
        if p == "on":
            return objs[g[1]][1] == g[2]
        if p == "in":
            return objs[g[1]][2] == g[2]
        if p == "at":
            return held != g[1] and objs[g[1]][0] == g[2]
        if p == "open":
            return objs[g[1]][3]
        if p == "closed":
            return not objs[g[1]][3]
        raise ValueError(f"unknown predicate {p}")

    def goal_holds(self, state) -> bool:
        return all(self.holds(state, g) for g in self.goal)


def _something_on(objs, i):
    for k, o in enumerate(objs):
        if o[1] == i:
            return k
    return -1


def apply(dom: Domain, state, action):
    """Apply one resolved action. Returns (new_state, None) or (None, error message).

    Resolved actions: ("move_to", r) ("open", d) ("close", d) ("grasp", i)
    ("place", i, t) with t an int index or a region str, ("push", i, r).
    """
    held, objs = state
    op = action[0]
    N = dom.names
    if op == "move_to":
        return state, None
    if op in ("open", "close"):
        d = action[1]
        if dom.kinds[d] != "drawer":
            return None, f"{op} failed: {N[d]} is not a drawer"
        if held != -1:
            return None, f"{op} failed: gripper is holding {N[held]}"
        r, on, ins, is_open = objs[d]
        if op == "open" and is_open:
            return None, f"open failed: {N[d]} is already open"
        if op == "close" and not is_open:
            return None, f"close failed: {N[d]} is already closed"
        new = list(objs)
        new[d] = (r, on, ins, op == "open")
        return (held, tuple(new)), None
    if op == "grasp":
        i = action[1]
        if held != -1:
            return None, f"grasp failed: gripper is already holding {N[held]}"
        if dom.kinds[i] not in BLOCK_KINDS:
            return None, f"grasp failed: {N[i]} is a {dom.kinds[i]} and cannot be grasped"
        k = _something_on(objs, i)
        if k != -1:
            return None, f"grasp blocked: {N[k]} is on {N[i]}"
        r, on, ins, _ = objs[i]
        if ins != -1 and dom.kinds[ins] == "drawer" and not objs[ins][3]:
            return None, f"grasp blocked: {N[i]} is inside closed drawer {N[ins]}"
        new = list(objs)
        new[i] = (r, -1, -1, False)
        return (i, tuple(new)), None
    if op == "place":
        i, t = action[1], action[2]
        if held != i:
            if held == -1:
                return None, f"place failed: not holding {N[i]}"
            return None, f"place failed: holding {N[held]}, not {N[i]}"
        new = list(objs)
        if isinstance(t, str):
            new[i] = (t, -1, -1, False)
            return (-1, tuple(new)), None
        if t == i:
            return None, f"place failed: cannot place {N[i]} on itself"
        tk = dom.kinds[t]
        tr, _, tins, topen = objs[t]
        if tk in BLOCK_KINDS:
            k = _something_on(objs, t)
            if k != -1:
                return None, f"place failed: {N[k]} is already on {N[t]}"
            if tins != -1 and dom.kinds[tins] == "drawer" and not objs[tins][3]:
                return None, f"place failed: {N[t]} is inside closed drawer {N[tins]}"
            # an object stacked on a block inside a container is also inside that container
            new[i] = (tr, t, tins, False)
        elif tk == "bowl":
            new[i] = (tr, -1, t, False)
        else:  # drawer
            if not topen:
                return None, f"place failed: drawer {N[t]} is closed"
            new[i] = (tr, -1, t, False)
        return (-1, tuple(new)), None
    if op == "push":
        i, reg = action[1], action[2]
        if held != -1:
            return None, f"push failed: gripper is holding {N[held]}"
        if dom.kinds[i] not in BLOCK_KINDS:
            return None, f"push failed: {N[i]} is a {dom.kinds[i]} and cannot be pushed"
        k = _something_on(objs, i)
        if k != -1:
            return None, f"push blocked: {N[k]} is on {N[i]}"
        r, on, ins, _ = objs[i]
        if ins != -1:
            return None, f"push failed: {N[i]} is inside {N[ins]}"
        if on != -1:
            return None, f"push failed: {N[i]} is on {N[on]}, not on the table"
        if reg not in ADJACENT[r]:
            return None, f"push failed: {reg} is not adjacent to {r}"
        new = list(objs)
        new[i] = (reg, -1, -1, False)
        return (held, tuple(new)), None
    raise ValueError(f"unknown op {op}")


# ---- parsing --------------------------------------------------------------------------
def extract_plan(plan_text: str):
    """Return the list of step dicts, or raise ValueError with a reason."""
    if not isinstance(plan_text, str):
        raise ValueError("output is not text")
    dec = json.JSONDecoder()
    obj = None
    pos = plan_text.find("{")
    while pos != -1:
        try:
            cand, _ = dec.raw_decode(plan_text, pos)
            if isinstance(cand, dict):
                obj = cand
                break
        except json.JSONDecodeError:
            pass
        pos = plan_text.find("{", pos + 1)
    if obj is None:
        raise ValueError("no JSON object found")
    if set(obj.keys()) != {"plan"}:
        raise ValueError(f"top-level keys must be exactly ['plan'], got {sorted(obj.keys())}")
    plan = obj["plan"]
    if not isinstance(plan, list):
        raise ValueError("'plan' must be a list")
    for n, step in enumerate(plan):
        if not isinstance(step, dict):
            raise ValueError(f"step {n} is not an object")
        op = step.get("op")
        if op not in OPS:
            raise ValueError(f"step {n}: unknown op {op!r}")
        want = {"op", *OPS[op]}
        if set(step.keys()) != want:
            raise ValueError(f"step {n}: keys for {op} must be {sorted(want)}, got {sorted(step.keys())}")
        for k in OPS[op]:
            if not isinstance(step[k], str):
                raise ValueError(f"step {n}: {k} must be a string")
    return plan


def _resolve(dom: Domain, step: dict):
    """Turn a parsed step into a resolved action, or return an error string."""
    op = step["op"]

    def obj(key):
        name = step[key]
        if name not in dom.idx:
            raise LookupError(f"{op} failed: unknown object {name!r}")
        return dom.idx[name]

    def region(key):
        r = step[key]
        if r not in _REGION_SET:
            raise LookupError(f"{op} failed: unknown region {r!r}")
        return r

    try:
        if op == "move_to":
            return ("move_to", region("region"))
        if op in ("open", "close", "grasp"):
            return (op, obj("obj"))
        if op == "push":
            return ("push", obj("obj"), region("region"))
        if op == "place":
            t = step["target"]
            tgt = t if t in _REGION_SET else obj("target")
            return ("place", obj("obj"), tgt)
    except LookupError as e:
        return str(e)
    raise ValueError(op)


def execute(scene: Scene, plan_text: str) -> Result:
    try:
        plan = extract_plan(plan_text)
    except ValueError as e:
        return Result(False, 0, 0, False, f"unparseable: {e}")
    dom = Domain(scene)
    state = dom.initial_state()
    n_actions = 0
    for step in plan:
        n_actions += 1
        act = _resolve(dom, step)
        if isinstance(act, str):
            return Result(False, n_actions, 1, True, act)
        new, err = apply(dom, state, act)
        if err is not None:
            return Result(False, n_actions, 1, True, err)
        state = new
    ok = dom.goal_holds(state)
    return Result(ok, n_actions, 0, True, None if ok else "goal not satisfied")


def trace(scene: Scene, plan_text: str):
    """States after each executed action (for rendering). Returns (states, result)."""
    res = execute(scene, plan_text)
    dom = Domain(scene)
    states = [dom.initial_state()]
    if not res.parsed:
        return states, res
    state = states[0]
    for step in extract_plan(plan_text):
        act = _resolve(dom, step)
        if isinstance(act, str):
            break
        new, err = apply(dom, state, act)
        if err is not None:
            break
        state = new
        states.append(state)
    return states, res
