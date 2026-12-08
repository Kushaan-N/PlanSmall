import json

from tabletop_sim.api import Obj, Scene


def make_scene(objs, goal, instruction="test", difficulty="easy", seed=0):
    objects = tuple(Obj(**o) for o in objs)
    return Scene(seed=seed, difficulty=difficulty, objects=objects, instruction=instruction,
                 goal=tuple(tuple(g) for g in goal))


def plan(*steps):
    return json.dumps({"plan": list(steps)})


def o(name, kind, color, region="left", on=None, inside=None, is_open=False):
    return dict(name=name, kind=kind, color=color, region=region, on=on, inside=inside, is_open=is_open)
