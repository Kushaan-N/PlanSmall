import json

import pytest

from tabletop_sim.api import SCHEMA_VERSION, Scene, execute, generate, optimal_plan


def test_schema_version():
    assert SCHEMA_VERSION == 1


@pytest.mark.parametrize("seed", range(50))
def test_optimal_plan_succeeds_easy(seed):
    scene = generate(seed, "easy")
    res = execute(scene, json.dumps({"plan": optimal_plan(scene)}))
    assert res.success and res.parsed and res.n_illegal == 0


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard", "heldout"])
def test_roundtrip_dict(difficulty):
    scene = generate(123, difficulty)
    d = json.loads(json.dumps(scene.to_dict()))
    assert Scene.from_dict(d) == scene
    assert scene.to_prompt() == Scene.from_dict(d).to_prompt()


def test_prompt_mentions_all_objects_and_instruction():
    scene = generate(5, "hard")
    p = scene.to_prompt()
    for ob in scene.objects:
        assert ob.name in p
    assert scene.instruction in p
