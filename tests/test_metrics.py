import json

from plansmall.eval.metrics import aggregate, to_markdown


def row(seed, diff, success, parsed=True, illegal=0, n_actions=2, opt=2, ntok=20):
    return {"seed": seed, "difficulty": diff, "n_tokens": ntok, "opt_len": opt,
            "result": {"success": success, "n_actions": n_actions, "n_illegal": illegal, "parsed": parsed,
                       "first_error": None}}


def test_metrics_hand_made(tmp_path):
    rows = [
        # seed 0, easy: 2 success (ratio 1.0 and 2.0), 1 illegal, 1 unparseable
        row(0, "easy", True, n_actions=2, opt=2, ntok=10),
        row(0, "easy", True, n_actions=4, opt=2, ntok=30),
        row(0, "easy", False, illegal=1, ntok=20),
        row(0, "easy", False, parsed=False, n_actions=0, ntok=40),
        # seed 1, easy: all succeed optimally
        row(1, "easy", True, ntok=10), row(1, "easy", True, ntok=10),
        row(1, "easy", True, ntok=10), row(1, "easy", True, ntok=10),
    ]
    p = tmp_path / "samples.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    agg = aggregate(rows)
    e = agg["easy"]
    assert e["success_rate"]["per_seed"] == [0.5, 1.0]
    assert abs(e["success_rate"]["mean"] - 0.75) < 1e-9
    assert abs(e["success_rate"]["std"] - 0.3535533905932738) < 1e-9
    assert e["illegal_rate"]["per_seed"] == [0.25, 0.0]
    assert e["parse_rate"]["per_seed"] == [0.75, 1.0]
    assert e["efficiency_ratio"]["per_seed"] == [1.5, 1.0]
    assert e["tokens_per_plan"]["per_seed"] == [25.0, 10.0]
    assert agg["all"]["success_rate"]["mean"] == e["success_rate"]["mean"]
    assert "| easy |" in to_markdown(agg)


def test_efficiency_none_when_no_success():
    agg = aggregate([row(0, "hard", False), row(0, "hard", False)])
    assert agg["hard"]["efficiency_ratio"]["mean"] is None
    assert "n/a" in to_markdown(agg)


def test_eval_pipeline_oracle(tmp_path):
    from plansmall.eval.run import main
    out = tmp_path / "oracle"
    main(["--model", "oracle", "--backend", "oracle", "--fresh", "--n", "40", "--seeds", "0", "1",
          "--out", str(out)])
    m = json.loads((out / "metrics.json").read_text())["metrics"]
    for g in ("easy", "medium", "hard", "heldout", "all"):
        assert m[g]["success_rate"]["mean"] == 1.0
        assert m[g]["efficiency_ratio"]["mean"] == 1.0
    assert len((out / "samples.jsonl").read_text().splitlines()) == 80
    assert (out / "metrics.md").exists()


def test_committed_test_set_matches_generator():
    from pathlib import Path

    from plansmall.eval.run import TEST_PATH, test_scenes
    if not Path(TEST_PATH).exists():
        return
    lines = Path(TEST_PATH).read_text().splitlines()
    want = test_scenes()
    assert len(lines) == len(want) == 2000
    assert all(json.loads(line) == s.to_dict() for line, s in zip(lines, want))
