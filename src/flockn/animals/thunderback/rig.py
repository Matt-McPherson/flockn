"""Cairn; +Y up, forward -Z. All landmarks cm in bind space."""

import numpy as np

SEED = 42791
FPS = 30
FRAMES = {"Survey": 120, "Stride": 48, "Roar": 96}
PELVIS = np.array([0.0, 675.0, 345.0])
CHEST = np.array([0.0, 850.0, -25.0])
HEAD = np.array([0.0, 1070.0, -310.0])
JAW = np.array([0.0, 997.0, -476.0])


def chains():
    for side, s in [("R", 1), ("L", -1)]:
        yield (
            side,
            "arm",
            np.array([(344, 980, -170), (535, 626, -56), (529, 185, -359), (528, 0, -435)], float)
            * [s, 1, 1],
        )
        yield (
            side,
            "leg",
            np.array([(184, 666, 350), (265, 394, 140), (245, 103, 425), (240, 0, 356)], float)
            * [s, 1, 1],
        )


def bones():
    R = {
        "root": (None, np.zeros(3)),
        "pelvis": ("root", PELVIS),
        "chest": ("pelvis", CHEST),
        "head": ("chest", HEAD),
        "jaw": ("head", JAW),
    }
    for side, kind, P in chains():
        parent, roles = (
            ("chest", ["shoulder", "elbow", "wrist", "knuckle"])
            if kind == "arm"
            else ("pelvis", ["hip", "knee", "ankle", "sole"])
        )
        for role, p in zip(roles, P):
            R[role + side] = (parent, p)
            parent = role + side
    return R
