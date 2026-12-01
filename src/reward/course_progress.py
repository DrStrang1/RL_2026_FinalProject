"""Two latched simulator milestones for the course bowl-to-plate task."""
import math
import re
from pathlib import Path


class BowlProgress:
    def __init__(self, bddl):
        goal = Path(bddl).read_text().split("(:goal", 1)[-1]
        match = re.search(r"\(On\s+(akita_black_bowl_\d+)\s+(plate_\d+)\)", goal, re.I)
        if match is None:
            raise ValueError(f"the course probe requires a bowl-on-plate goal in {bddl}")
        self.bowl, self.plate = (name.lower() + "_pos" for name in match.groups())
        self.initial_z = None
        self.lifted = self.over_plate = False

    def reset(self, obs):
        self.initial_z = float(obs[self.bowl][2])
        self.lifted = self.over_plate = False

    def observe(self, obs):
        x, y, z = map(float, obs[self.bowl])
        px, py, pz = map(float, obs[self.plate])
        if self.initial_z is None or not all(map(math.isfinite, (self.initial_z, x, y, z, px, py, pz))):
            raise ValueError("invalid object position in milestone probe")
        self.lifted |= z >= self.initial_z + 0.03
        self.over_plate |= self.lifted and math.hypot(x - px, y - py) <= 0.05 and z >= pz + 0.015

    def summary(self):
        return {"progress_steps_completed": int(self.lifted) + int(self.over_plate),
                "progress_steps_total": 2,
                "milestone_flags": {"bowl_lifted": self.lifted, "bowl_over_plate": self.over_plate}}
