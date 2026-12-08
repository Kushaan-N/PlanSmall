import json
import time

import pytest

from tabletop_sim.api import HELDOUT_PAIRS, execute, generate
from tabletop_sim.generator import HELDOUT_TEMPLATES, TRAIN_TEMPLATES, LEVELS

LEVEL_NAMES = list(LEVELS)


@pytest.mark.parametrize("difficulty", LEVEL_NAMES)
def test_determinism(difficulty):
    for s in range(50):
        assert generate(s, difficulty) == generate(s, difficulty)
    assert generate(1, difficulty) != generate(2, difficulty)


def test_speed_10k():
    t = time.time()
    for d in LEVEL_NAMES:
        for s in range(2500):
            generate(s, d)
    assert time.time() - t < 10


@pytest.mark.parametrize("difficulty", LEVEL_NAMES)
def test_level_constraints(difficulty):
    lo, hi = LEVELS[difficulty]["n"]
    klo, khi = LEVELS[difficulty]["k"]
    for s in range(300):
        sc = generate(s, difficulty)
        kinds = [o.kind for o in sc.objects]
        assert lo <= len(sc.objects) <= hi
        assert klo <= len(sc.goal) <= khi
        names = [o.name for o in sc.objects]
        assert len(set(names)) == len(names)
        stacked = [o for o in sc.objects if o.on is not None]
        if difficulty == "easy":
            assert "drawer" not in kinds and not stacked
        if difficulty == "medium":
            n_stacks = len(stacked)
            has_closed_drawer = any(o.kind == "drawer" and not o.is_open for o in sc.objects)
            assert n_stacks + int(has_closed_drawer) <= 1
        if difficulty in ("hard", "heldout"):
            assert any(o.kind == "drawer" and not o.is_open for o in sc.objects)
            assert stacked
            colors = [o.color for o in sc.objects]
            assert len(set(colors)) < len(colors)


@pytest.mark.parametrize("difficulty", LEVEL_NAMES)
def test_goal_not_already_true(difficulty):
    for s in range(300):
        sc = generate(s, difficulty)
        assert not execute(sc, json.dumps({"plan": []})).success


def test_heldout_pairs_only_in_heldout():
    for d in ("easy", "medium", "hard"):
        for s in range(2000):
            for o in generate(s, d).objects:
                assert (o.color, o.kind) not in HELDOUT_PAIRS, (d, s, o)
    for s in range(300):
        assert any((o.color, o.kind) in HELDOUT_PAIRS for o in generate(s, "heldout").objects)


def test_templates_disjoint_and_counts():
    assert len(TRAIN_TEMPLATES) == 24 and len(HELDOUT_TEMPLATES) == 6
    assert not set(TRAIN_TEMPLATES) & set(HELDOUT_TEMPLATES)
    assert not {s for s, _ in TRAIN_TEMPLATES} & {s for s, _ in HELDOUT_TEMPLATES}
    assert not {f for _, f in TRAIN_TEMPLATES} & {f for _, f in HELDOUT_TEMPLATES}


def test_all_goal_types_appear():
    seen = set()
    for d in LEVEL_NAMES:
        for s in range(500):
            seen |= {g[0] for g in generate(s, d).goal}
    assert seen == {"on", "in", "at", "open", "closed"}
