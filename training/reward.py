"""GRPO reward from the symbolic simulator (CLAUDE.md section 4).

reward(scene_dict, completion_text) -> float
reward_components(...) -> {"objective": success in [0, 1], "shaping": {name: signed value}, "reward": total}

The split form matches Halo's environment grade (EpisodeGrade(objective, shaping), docs/halo
agent-docs/training-methods/async-grpo/environments/custom.md): objective = success, shaping = the penalties.
Coefficients live in training/configs/reward.yaml.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from tabletop_sim.api import Scene, execute, generate, optimal_plan

REWARD_YAML = Path(__file__).parent / "configs" / "reward.yaml"
SHAPING_COMPONENTS = ("efficiency", "illegal", "unparseable")


@lru_cache(maxsize=8)
def load_coefs(path: str = str(REWARD_YAML)) -> dict:
    with open(path) as f:
        c = yaml.safe_load(f)
    return {k: float(c[k]) for k in ("success_coef", "extra_action_coef", "illegal_coef", "unparseable_coef")}


_OPT_LEN: dict[tuple, int] = {}


def optimal_length(scene: Scene) -> int:
    """len(optimal_plan), cached per scene layout + goal (paraphrased rows share it, so the plan is the same)."""
    key = (scene.seed, scene.difficulty, scene.objects, scene.goal)
    if key not in _OPT_LEN:
        _OPT_LEN[key] = len(optimal_plan(scene))
    return _OPT_LEN[key]


def _scene(scene_or_dict) -> Scene:
    if isinstance(scene_or_dict, Scene):
        return scene_or_dict
    if isinstance(scene_or_dict, dict) and "objects" in scene_or_dict:
        return Scene.from_dict(scene_or_dict)
    if isinstance(scene_or_dict, dict):  # {"seed": ..., "difficulty": ...}
        return generate(int(scene_or_dict["seed"]), scene_or_dict["difficulty"])
    raise TypeError(f"expected a Scene, a Scene.to_dict() or {{seed, difficulty}}, got {type(scene_or_dict)}")


def reward_components(scene_or_dict, completion_text: str, coefs: dict | None = None) -> dict:
    c = coefs or load_coefs()
    scene = _scene(scene_or_dict)
    res = execute(scene, completion_text)
    success = 1.0 if res.success else 0.0
    unparseable = 0.0 if res.parsed else 1.0
    illegal = 1.0 if res.n_illegal > 0 else 0.0
    extra = max(0, res.n_actions - optimal_length(scene)) if res.parsed else 0
    shaping = {
        "efficiency": -c["extra_action_coef"] * extra,
        "illegal": -c["illegal_coef"] * illegal,
        "unparseable": -c["unparseable_coef"] * unparseable,
    }
    objective = success
    return {"objective": objective, "shaping": shaping,
            "reward": c["success_coef"] * objective + sum(shaping.values()),
            "success": res.success, "n_actions": res.n_actions, "extra_actions": extra,
            "first_error": res.first_error}


def reward(scene_or_dict, completion_text: str) -> float:
    return reward_components(scene_or_dict, completion_text)["reward"]
