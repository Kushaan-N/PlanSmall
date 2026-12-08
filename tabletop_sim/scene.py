"""Scene and object dataclasses plus the single prompt format."""
from __future__ import annotations

from dataclasses import asdict, dataclass

SCHEMA_VERSION = 1

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
KINDS = ["cube", "cylinder", "bowl", "drawer"]
BLOCK_KINDS = ("cube", "cylinder")
CONTAINER_KINDS = ("bowl", "drawer")
REGIONS = ["left", "center", "right", "shelf"]
ADJACENT = {
    "left": ("center",),
    "center": ("left", "right", "shelf"),
    "right": ("center",),
    "shelf": ("center",),
}
DIFFICULTIES = ["easy", "medium", "hard", "heldout"]
HELDOUT_PAIRS = {("purple", "cylinder"), ("orange", "cube"), ("yellow", "bowl")}


@dataclass(frozen=True)
class Obj:
    name: str
    kind: str
    color: str
    region: str
    on: str | None
    inside: str | None
    is_open: bool = False


@dataclass(frozen=True)
class Scene:
    seed: int
    difficulty: str
    objects: tuple[Obj, ...]
    instruction: str
    goal: tuple[tuple, ...]

    def obj(self, name: str) -> Obj:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)

    def to_prompt(self) -> str:
        """THE ONLY prompt format. Used by SFT data, GRPO and eval."""
        lines = []
        for o in self.objects:
            if o.kind == "drawer":
                state = "open" if o.is_open else "closed"
                lines.append(f"- {o.name}: {state} drawer, {o.region} region")
            elif o.kind == "bowl":
                lines.append(f"- {o.name}: bowl, {o.region} region")
            else:
                if o.on is not None:
                    where = f"on {o.on}"
                elif o.inside is not None:
                    where = f"inside {o.inside}"
                else:
                    where = "on the table"
                lines.append(f"- {o.name}: {o.kind}, {where}, {o.region} region")
        scene_txt = "\n".join(lines)
        return (
            "You are a tabletop robot task planner. Output a plan of robot primitives that achieves the instruction.\n"
            "\n"
            "Regions: left, center, right, shelf. Adjacent pairs: left-center, center-right, center-shelf.\n"
            "Primitives (execution stops at the first illegal action):\n"
            '- {"op": "move_to", "region": R}: move the arm; no effect on objects.\n'
            '- {"op": "open", "obj": D} / {"op": "close", "obj": D}: drawer D; gripper must be empty.\n'
            '- {"op": "grasp", "obj": X}: gripper must be empty, nothing may be on X, X is a cube or cylinder, '
            "and if X is inside a drawer that drawer must be open.\n"
            '- {"op": "place", "obj": X, "target": T}: X must be held; T is a region name, a cube or cylinder '
            "with nothing on it, a bowl, or an open drawer.\n"
            '- {"op": "push", "obj": X, "region": R}: gripper empty, X is a cube or cylinder on the table with '
            "nothing on it and not inside anything, R adjacent to X's region.\n"
            "\n"
            "Scene:\n"
            f"{scene_txt}\n"
            "\n"
            f"Instruction: {self.instruction}\n"
            "\n"
            'Respond with only a JSON object of the form {"plan": [...]} using the fewest actions possible.'
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "objects": [asdict(o) for o in self.objects],
            "instruction": self.instruction,
            "goal": [list(g) for g in self.goal],
        }

    @staticmethod
    def from_dict(d: dict) -> "Scene":
        return Scene(
            seed=int(d["seed"]),
            difficulty=d["difficulty"],
            objects=tuple(Obj(**o) for o in d["objects"]),
            instruction=d["instruction"],
            goal=tuple(tuple(g) for g in d["goal"]),
        )
