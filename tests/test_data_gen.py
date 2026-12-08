import dataclasses
import json

from plansmall.eval.contamination import canonical_hash, check, ngrams
from tabletop_sim.api import generate
from training.data_gen.make_sft import plan_text, scene_row, sft_scenes
from training.data_gen.paraphrase import clean_rewrite, parse_goal, teacher_messages


def test_sft_scenes_deterministic_and_seed_ranges():
    a, b = sft_scenes(5, 5), sft_scenes(5, 5)
    assert a == b
    assert [s.seed for s in a] == list(range(10))
    assert [s.difficulty for s in a] == ["easy"] * 5 + ["medium"] * 5


def test_scene_row_columns_and_completion():
    s = generate(3, "medium")
    r = scene_row(s, None)
    assert r["messages"][1]["content"] == r["completion"] == plan_text(s)
    assert json.loads(r["scene_json"]) == s.to_dict()
    assert r["source"] == "bfs" and r["teacher_model"] == ""


def test_clean_rewrite_filters():
    assert clean_rewrite('"Put the red cube on the shelf."') == "Put the red cube on the shelf."
    assert clean_rewrite("Rewritten instruction: Move it.") == "Move it."
    assert clean_rewrite("Place the red_cube on the shelf.") is None
    assert clean_rewrite("a\n\nb") is None


def test_parse_goal():
    assert parse_goal('ok {"goal": [["at", "red_cube", "left"], ["open", "d"]]}') == {
        ("at", "red_cube", "left"), ("open", "d")}
    assert parse_goal("no json") is None


def test_teacher_prompt_has_scene_and_instruction():
    s = generate(11, "medium")
    m = teacher_messages(s)
    assert s.instruction in m[1]["content"] and s.objects[0].name in m[1]["content"]


def test_contamination_detects_exact_and_ignores_template_overlap():
    ev = [generate(1_000_500 + i, "medium").to_dict() for i in range(20)]
    same = [{"scene_json": json.dumps(ev[3])}]
    rep = check(same, ev)
    assert len(rep["exact"]) == 1
    # same layout, reworded instruction sharing a 13-gram: near-duplicate
    s = generate(1_000_503, "medium")
    reworded = dataclasses.replace(s, instruction="Hey " + s.instruction + " thanks")
    if len(ngrams(s.instruction)) > 0:
        rep = check([{"scene_json": json.dumps(reworded.to_dict())}], ev)
        assert len(rep["near"]) == 1 and not rep["exact"]
    train = [{"scene_json": json.dumps(generate(i, "medium").to_dict())} for i in range(200)]
    rep = check(train, ev)
    assert not rep["exact"] and not rep["near"]
    assert canonical_hash(ev[0]) == canonical_hash(json.loads(json.dumps(ev[0])))
