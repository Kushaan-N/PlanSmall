import json
import time

import pytest

from tabletop_sim.api import execute, generate, optimal_plan
from tabletop_sim.planner import bfs_plan


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard", "heldout"])
def test_solves_500_and_plans_verify(difficulty):
    t = time.time()
    for s in range(500):
        sc = generate(1_000_000 + s, difficulty)
        p = optimal_plan(sc)
        assert execute(sc, json.dumps({"plan": p})).success, (difficulty, s)
    assert (time.time() - t) / 500 < 0.5


def test_optimal_vs_bfs_easy():
    for s in range(100):
        sc = generate(s, "easy")
        assert len(optimal_plan(sc)) == len(bfs_plan(sc)), s


def test_optimal_vs_bfs_medium_sample():
    for s in range(20):
        sc = generate(s, "medium")
        assert len(optimal_plan(sc)) == len(bfs_plan(sc)), s


def test_plans_never_use_move_to():
    for s in range(50):
        assert all(st["op"] != "move_to" for st in optimal_plan(generate(s, "hard")))


def test_deterministic():
    sc = generate(42, "hard")
    assert optimal_plan(sc) == optimal_plan(sc)
