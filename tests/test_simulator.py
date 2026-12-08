import json

from helpers import make_scene, o, plan

from tabletop_sim.api import execute

G = lambda op, obj, **kw: {"op": op, "obj": obj, **kw}  # noqa: E731

# A scene with a stack, a bowl, a closed drawer with a cube in it.
BASE = [
    o("red_cube", "cube", "red", "left"),
    o("green_cube", "cube", "green", "left", on="red_cube"),
    o("blue_cylinder", "cylinder", "blue", "right"),
    o("yellow_cube", "cube", "yellow", "center"),
    o("blue_bowl", "bowl", "blue", "center"),
    o("red_drawer", "drawer", "red", "shelf"),
    o("green_cylinder", "cylinder", "green", "shelf", inside="red_drawer"),
]


def scene(goal):
    return make_scene(BASE, goal, difficulty="hard")


def run(goal, *steps):
    return execute(scene(goal), plan(*steps))


# ---- successes ---------------------------------------------------------------------------
def test_simple_place_on_region():
    r = run([("at", "blue_cylinder", "left")], G("grasp", "blue_cylinder"),
            G("place", "blue_cylinder", target="left"))
    assert r.success and r.n_actions == 2 and r.n_illegal == 0 and r.parsed and r.first_error is None


def test_push_adjacent_succeeds():
    r = run([("at", "blue_cylinder", "center")], G("push", "blue_cylinder", region="center"))
    assert r.success and r.n_actions == 1


def test_place_in_bowl():
    r = run([("in", "yellow_cube", "blue_bowl")], G("grasp", "yellow_cube"),
            G("place", "yellow_cube", target="blue_bowl"))
    assert r.success


def test_place_in_bowl_updates_region():
    r = run([("at", "blue_cylinder", "center")], G("grasp", "blue_cylinder"),
            G("place", "blue_cylinder", target="blue_bowl"))
    assert r.success


def test_unstack_then_grasp_bottom():
    r = run([("at", "red_cube", "right")], G("grasp", "green_cube"), G("place", "green_cube", target="center"),
            G("grasp", "red_cube"), G("place", "red_cube", target="right"))
    assert r.success and r.n_actions == 4


def test_open_drawer_and_take_out():
    r = run([("at", "green_cylinder", "center")], G("open", "red_drawer"), G("grasp", "green_cylinder"),
            G("place", "green_cylinder", target="center"))
    assert r.success


def test_put_in_drawer_and_close():
    r = run([("in", "yellow_cube", "red_drawer"), ("closed", "red_drawer")], G("open", "red_drawer"),
            G("grasp", "yellow_cube"), G("place", "yellow_cube", target="red_drawer"), G("close", "red_drawer"))
    assert r.success and r.n_actions == 4


def test_stack_on_cube():
    r = run([("on", "yellow_cube", "blue_cylinder")], G("grasp", "yellow_cube"),
            G("place", "yellow_cube", target="blue_cylinder"))
    assert r.success


def test_stack_on_block_in_bowl_counts_as_in_bowl():
    r = run([("in", "blue_cylinder", "blue_bowl")], G("grasp", "yellow_cube"),
            G("place", "yellow_cube", target="blue_bowl"), G("grasp", "blue_cylinder"),
            G("place", "blue_cylinder", target="yellow_cube"))
    assert r.success


def test_gripper_need_not_be_empty_at_end():
    r = run([("open", "red_drawer")], G("open", "red_drawer"), G("grasp", "yellow_cube"))
    assert r.success


def test_success_then_pointless_move_to():
    r = run([("at", "blue_cylinder", "center")], G("push", "blue_cylinder", region="center"),
            {"op": "move_to", "region": "left"})
    assert r.success and r.n_actions == 2 and r.n_illegal == 0


def test_move_to_counts_as_action_and_has_no_effect():
    r = run([("at", "blue_cylinder", "center")], {"op": "move_to", "region": "center"})
    assert not r.success and r.n_actions == 1 and r.n_illegal == 0 and r.parsed


def test_held_object_is_not_at_region():
    r = run([("at", "blue_cylinder", "right")], G("grasp", "blue_cylinder"))
    assert not r.success and r.first_error == "goal not satisfied"


def test_partial_goal_fails():
    r = run([("at", "blue_cylinder", "center"), ("at", "yellow_cube", "left")],
            G("push", "blue_cylinder", region="center"))
    assert not r.success and r.n_illegal == 0


# ---- illegal actions --------------------------------------------------------------------
def test_grasp_object_under_stack():
    r = run([("at", "red_cube", "right")], G("grasp", "red_cube"))
    assert not r.success and r.n_illegal == 1 and r.n_actions == 1
    assert r.first_error == "grasp blocked: green_cube is on red_cube"


def test_grasp_while_holding():
    r = run([("at", "red_cube", "right")], G("grasp", "yellow_cube"), G("grasp", "blue_cylinder"))
    assert r.n_illegal == 1 and r.n_actions == 2 and "already holding yellow_cube" in r.first_error


def test_grasp_bowl():
    r = run([("at", "blue_bowl", "left")], G("grasp", "blue_bowl"))
    assert r.n_illegal == 1 and "cannot be grasped" in r.first_error


def test_grasp_drawer():
    r = run([("open", "red_drawer")], G("grasp", "red_drawer"))
    assert r.n_illegal == 1


def test_grasp_inside_closed_drawer():
    r = run([("at", "green_cylinder", "center")], G("grasp", "green_cylinder"))
    assert r.n_illegal == 1 and "closed drawer" in r.first_error


def test_place_into_closed_drawer():
    r = run([("in", "yellow_cube", "red_drawer")], G("grasp", "yellow_cube"),
            G("place", "yellow_cube", target="red_drawer"))
    assert r.n_illegal == 1 and r.n_actions == 2 and "closed" in r.first_error


def test_place_on_occupied_cube():
    r = run([("on", "yellow_cube", "red_cube")], G("grasp", "yellow_cube"),
            G("place", "yellow_cube", target="red_cube"))
    assert r.n_illegal == 1 and r.first_error == "place failed: green_cube is already on red_cube"


def test_place_without_holding():
    r = run([("at", "yellow_cube", "left")], G("place", "yellow_cube", target="left"))
    assert r.n_illegal == 1 and "not holding" in r.first_error


def test_place_wrong_object():
    r = run([("at", "yellow_cube", "left")], G("grasp", "blue_cylinder"), G("place", "yellow_cube", target="left"))
    assert r.n_illegal == 1 and "holding blue_cylinder" in r.first_error


def test_place_on_itself():
    r = run([("at", "yellow_cube", "left")], G("grasp", "yellow_cube"), G("place", "yellow_cube", target="yellow_cube"))
    assert r.n_illegal == 1


def test_push_non_adjacent():
    r = run([("at", "blue_cylinder", "left")], G("push", "blue_cylinder", region="left"))
    assert r.n_illegal == 1 and "not adjacent" in r.first_error


def test_push_shelf_to_left_not_adjacent():
    sc = make_scene([o("red_cube", "cube", "red", "shelf")], [("at", "red_cube", "left")])
    r = execute(sc, plan(G("push", "red_cube", region="left")))
    assert r.n_illegal == 1


def test_push_blocked_by_stack():
    r = run([("at", "red_cube", "center")], G("push", "red_cube", region="center"))
    assert r.n_illegal == 1 and "push blocked" in r.first_error


def test_push_object_in_bowl():
    sc = make_scene([o("blue_bowl", "bowl", "blue", "center"),
                     o("red_cube", "cube", "red", "center", inside="blue_bowl")], [("at", "red_cube", "left")])
    r = execute(sc, plan(G("push", "red_cube", region="left")))
    assert r.n_illegal == 1 and "inside" in r.first_error


def test_push_while_holding():
    r = run([("at", "blue_cylinder", "center")], G("grasp", "yellow_cube"), G("push", "blue_cylinder", region="center"))
    assert r.n_illegal == 1


def test_open_while_holding():
    r = run([("open", "red_drawer")], G("grasp", "yellow_cube"), G("open", "red_drawer"))
    assert r.n_illegal == 1 and "holding" in r.first_error


def test_open_already_open_and_close_closed():
    assert run([("open", "red_drawer")], G("close", "red_drawer")).n_illegal == 1
    assert run([("open", "red_drawer")], G("open", "red_drawer"), G("open", "red_drawer")).n_illegal == 1


def test_open_non_drawer():
    assert run([("open", "red_drawer")], G("open", "blue_bowl")).n_illegal == 1


def test_unknown_object_is_illegal_not_unparseable():
    r = run([("open", "red_drawer")], G("grasp", "pink_cube"))
    assert r.parsed and r.n_illegal == 1 and "unknown object" in r.first_error


def test_unknown_region_is_illegal():
    r = run([("open", "red_drawer")], {"op": "move_to", "region": "ceiling"})
    assert r.parsed and r.n_illegal == 1


def test_execution_stops_at_first_illegal():
    r = run([("at", "blue_cylinder", "center")], G("grasp", "red_cube"),
            G("push", "blue_cylinder", region="center"))
    assert not r.success and r.n_actions == 1 and r.n_illegal == 1


# ---- parsing ------------------------------------------------------------------------------
def test_unknown_op_unparseable():
    r = run([("open", "red_drawer")], {"op": "teleport", "obj": "red_cube"})
    assert not r.parsed and not r.success and r.n_actions == 0 and r.first_error.startswith("unparseable")


def test_extra_top_level_key_unparseable():
    r = execute(scene([("open", "red_drawer")]), json.dumps({"plan": [G("open", "red_drawer")], "note": "hi"}))
    assert not r.parsed


def test_extra_step_key_unparseable():
    r = run([("open", "red_drawer")], {"op": "open", "obj": "red_drawer", "speed": "fast"})
    assert not r.parsed


def test_missing_step_key_unparseable():
    r = run([("at", "yellow_cube", "left")], G("grasp", "yellow_cube"), {"op": "place", "obj": "yellow_cube"})
    assert not r.parsed


def test_non_string_arg_unparseable():
    r = run([("open", "red_drawer")], {"op": "open", "obj": 3})
    assert not r.parsed


def test_plan_inside_code_fence():
    text = "Here is the plan:\n```json\n" + plan(G("open", "red_drawer")) + "\n```\n"
    r = execute(scene([("open", "red_drawer")]), text)
    assert r.parsed and r.success


def test_leading_whitespace_and_trailing_text():
    text = "\n\n   " + plan(G("open", "red_drawer")) + "  \nDone."
    assert execute(scene([("open", "red_drawer")]), text).success


def test_first_object_is_used():
    text = plan(G("open", "red_drawer")) + "\n" + plan(G("close", "red_drawer"))
    assert execute(scene([("open", "red_drawer")]), text).success


def test_empty_plan():
    r = execute(scene([("open", "red_drawer")]), '{"plan": []}')
    assert r.parsed and not r.success and r.n_actions == 0 and r.n_illegal == 0


def test_no_json_unparseable():
    r = execute(scene([("open", "red_drawer")]), "open the drawer please")
    assert not r.parsed and r.first_error.startswith("unparseable")


def test_truncated_json_unparseable():
    r = execute(scene([("open", "red_drawer")]), '{"plan": [{"op": "open", "obj": "red_dr')
    assert not r.parsed


def test_plan_not_a_list_unparseable():
    assert not execute(scene([("open", "red_drawer")]), '{"plan": {"op": "open"}}').parsed


def test_brace_in_prose_before_json():
    text = "Thinking {about it}... " + plan(G("open", "red_drawer"))
    assert execute(scene([("open", "red_drawer")]), text).success
