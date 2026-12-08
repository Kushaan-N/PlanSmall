import json

import pytest
from helpers import make_scene, o, plan

from training.reward import SHAPING_COMPONENTS, load_coefs, reward, reward_components
from tabletop_sim.api import generate, optimal_plan

G = lambda op, obj, **kw: {"op": op, "obj": obj, **kw}  # noqa: E731

# Goal: blue_cylinder in red_drawer (closed), green_cube (on red_cube) to the right. Optimal length 5.
OBJS = [
    o("red_cube", "cube", "red", "left"),
    o("green_cube", "cube", "green", "left", on="red_cube"),
    o("blue_cylinder", "cylinder", "blue", "center"),
    o("red_drawer", "drawer", "red", "shelf"),
]
GOAL = [("in", "blue_cylinder", "red_drawer"), ("at", "green_cube", "right")]
SCENE = make_scene(OBJS, GOAL, difficulty="medium", seed=7)
OPT = [G("open", "red_drawer"), G("grasp", "blue_cylinder"), G("place", "blue_cylinder", target="red_drawer"),
       G("grasp", "green_cube"), G("place", "green_cube", target="right")]


def test_optimal_length_is_five():
    assert len(optimal_plan(SCENE)) == 5


def test_optimal_plan_gets_one():
    assert reward(SCENE, plan(*OPT)) == pytest.approx(1.0)


def test_one_extra_action():
    assert reward(SCENE, plan({"op": "move_to", "region": "center"}, *OPT)) == pytest.approx(0.95)


def test_three_extra_actions():
    mv = {"op": "move_to", "region": "left"}
    assert reward(SCENE, plan(mv, *OPT[:3], mv, *OPT[3:], mv)) == pytest.approx(1.0 - 3 * 0.05)


def test_illegal_action():
    # grasp red_cube while green_cube is on it: illegal at step 1, no success
    r = reward_components(SCENE, plan(G("grasp", "red_cube"), *OPT))
    assert r["reward"] == pytest.approx(-0.5) and r["first_error"].startswith("grasp blocked")


def test_unparseable():
    assert reward(SCENE, "I would open the drawer first.") == pytest.approx(-1.0)


def test_extra_key_is_unparseable():
    assert reward(SCENE, json.dumps({"plan": OPT, "note": "hi"})) == pytest.approx(-1.0)


def test_partial_goal():
    # drawer goal done, green cube left where it is: legal, 3 actions (< optimal so no extra penalty), no success
    assert reward(SCENE, plan(*OPT[:3])) == pytest.approx(0.0)


def test_code_fence():
    text = "```json\n" + plan(*OPT) + "\n```"
    assert reward(SCENE, text) == pytest.approx(1.0)


def test_empty_plan():
    assert reward(SCENE, '{"plan": []}') == pytest.approx(0.0)


def test_illegal_after_success_steps_counts_illegal():
    # goal already reached, then an illegal grasp (gripper holds green_cube? no: grasp a drawer)
    r = reward_components(SCENE, plan(*OPT, G("grasp", "red_drawer")))
    assert not r["success"] and r["reward"] == pytest.approx(-0.5 - 0.05)


def test_components_sum_and_names():
    r = reward_components(SCENE, plan({"op": "move_to", "region": "center"}, *OPT))
    assert set(r["shaping"]) == set(SHAPING_COMPONENTS)
    assert 0.0 <= r["objective"] <= 1.0
    assert r["reward"] == pytest.approx(load_coefs()["success_coef"] * r["objective"] + sum(r["shaping"].values()))


def test_accepts_scene_dict_and_seed_dict():
    s = generate(123, "medium")
    text = json.dumps({"plan": optimal_plan(s)})
    assert reward(s.to_dict(), text) == pytest.approx(1.0)
    assert reward({"seed": 123, "difficulty": "medium"}, text) == pytest.approx(1.0)


def test_coefficients_from_yaml(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("success_coef: 1.0\nextra_action_coef: 0.2\nillegal_coef: 0.5\nunparseable_coef: 1.0\n")
    c = load_coefs(str(p))
    r = reward_components(SCENE, plan({"op": "move_to", "region": "center"}, *OPT), coefs=c)
    assert r["reward"] == pytest.approx(0.8)
