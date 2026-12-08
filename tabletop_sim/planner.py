"""Optimal planner: A* over symbolic states, using simulator.apply for all transitions.

Heuristic: a per-object lower bound on the number of actions that must touch each object,
summed over objects. Every primitive changes the state of exactly one object, so the sum is
admissible and A* returns a shortest plan. It is at least as strong as "number of unmet goal
conditions" (each unmet condition contributes at least 1 to its subject).
`move_to` is excluded from search (it never helps).
"""
from __future__ import annotations

import heapq
from itertools import count

from .scene import ADJACENT, REGIONS, Scene
from .simulator import Domain, apply


class PlannerError(RuntimeError):
    pass


def _successors(dom: Domain, state):
    held, objs = state
    if held == -1:
        for d in dom.drawers:
            yield ("close" if objs[d][3] else "open", d)
        for i in dom.blocks:
            yield ("grasp", i)
            r = objs[i][0]
            if objs[i][1] == -1 and objs[i][2] == -1:
                for reg in ADJACENT[r]:
                    yield ("push", i, reg)
    else:
        for reg in REGIONS:
            yield ("place", held, reg)
        for t in dom.blocks:
            if t != held:
                yield ("place", held, t)
        for t in dom.bowls:
            yield ("place", held, t)
        for t in dom.drawers:
            if objs[t][3]:
                yield ("place", held, t)


def _above(objs, i):
    """Indices of all objects stacked above i."""
    out = []
    cur = i
    while True:
        nxt = -1
        for k, o in enumerate(objs):
            if o[1] == cur:
                nxt = k
                break
        if nxt == -1:
            return out
        out.append(nxt)
        cur = nxt


def heuristic(dom: Domain, state) -> int:
    held, objs = state
    cost: dict[int, int] = {}

    def need(o, c):
        if cost.get(o, 0) < c:
            cost[o] = c

    closed_goal = {g[1] for g in dom.goal if g[0] == "closed"}
    for g in dom.goal:
        if dom.holds(state, g):
            continue
        p, s = g[0], g[1]
        if p in ("open", "closed"):
            need(s, 1)
            continue
        if held == s:
            need(s, 1)
        else:
            if p == "at" and g[2] in ADJACENT[objs[s][0]]:
                need(s, 1)
            else:
                need(s, 2)
            for k in _above(objs, s):
                need(k, 2)
            ins = objs[s][2]
            if ins != -1 and dom.kinds[ins] == "drawer" and not objs[ins][3]:
                need(ins, 2 if ins in closed_goal else 1)
        if p == "on":
            for k in _above(objs, g[2]):
                if k != s:
                    need(k, 2)
        if p == "in":
            c = g[2]
            if dom.kinds[c] == "drawer" and not objs[c][3]:
                need(c, 2 if c in closed_goal else 1)
    return sum(cost.values())


def _to_step(dom: Domain, act) -> dict:
    op = act[0]
    N = dom.names
    if op in ("open", "close", "grasp"):
        return {"op": op, "obj": N[act[1]]}
    if op == "push":
        return {"op": "push", "obj": N[act[1]], "region": act[2]}
    if op == "place":
        t = act[2]
        return {"op": "place", "obj": N[act[1]], "target": t if isinstance(t, str) else N[t]}
    raise ValueError(op)


def solve(scene: Scene, max_expansions: int = 500_000):
    """Return (plan_steps, n_expanded). Raises PlannerError if no plan is found."""
    dom = Domain(scene)
    start = dom.initial_state()
    if dom.goal_holds(start):
        return [], 0
    tie = count()
    g_best = {start: 0}
    parent = {start: None}
    openq = [(heuristic(dom, start), 0, next(tie), start)]
    expanded = 0
    while openq:
        f, neg_g, _, st = heapq.heappop(openq)
        g = -neg_g
        if g > g_best.get(st, 1 << 30):
            continue
        if dom.goal_holds(st):
            plan = []
            while parent[st] is not None:
                prev, act = parent[st]
                plan.append(_to_step(dom, act))
                st = prev
            return plan[::-1], expanded
        expanded += 1
        if expanded > max_expansions:
            raise PlannerError(f"expansion limit {max_expansions} hit (seed={scene.seed}, {scene.difficulty})")
        for act in _successors(dom, st):
            new, err = apply(dom, st, act)
            if err is not None:
                continue
            ng = g + 1
            if ng < g_best.get(new, 1 << 30):
                g_best[new] = ng
                parent[new] = (st, act)
                heapq.heappush(openq, (ng + heuristic(dom, new), -ng, next(tie), new))
    raise PlannerError(f"no plan exists (seed={scene.seed}, {scene.difficulty})")


def optimal_plan(scene: Scene) -> list[dict]:
    return solve(scene)[0]


def bfs_plan(scene: Scene, max_states: int = 2_000_000) -> list[dict]:
    """Uninformed breadth-first search, used only to test A* optimality."""
    from collections import deque

    dom = Domain(scene)
    start = dom.initial_state()
    if dom.goal_holds(start):
        return []
    parent = {start: None}
    q = deque([start])
    while q:
        st = q.popleft()
        for act in _successors(dom, st):
            new, err = apply(dom, st, act)
            if err is not None or new in parent:
                continue
            parent[new] = (st, act)
            if dom.goal_holds(new):
                plan = []
                while parent[new] is not None:
                    prev, a = parent[new]
                    plan.append(_to_step(dom, a))
                    new = prev
                return plan[::-1]
            q.append(new)
            if len(parent) > max_states:
                raise PlannerError("BFS state limit hit")
    raise PlannerError("no plan exists")
