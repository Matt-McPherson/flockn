"""Basalt; +Y up, forward -Z. All landmarks mm in bind space."""

import numpy as np

SEED = 27186
FPS = 30
FRAMES = {"Survey": 120, "Stride": 48, "Roar": 96}
PELVIS = np.array([0.0, 675.0, 345.0])
CHEST = np.array([0.0, 850.0, -25.0])
HEAD = np.array([0.0, 1050.0, -285.0])
JAW = np.array([0.0, 988.0, -457.0])


def chains():
    for side, s in [("R", 1), ("L", -1)]:
        yield (
            side,
            "arm",
            np.array([(307, 962, -157), (475, 620, -72), (474, 173, -335), (470, 0, -408)], float)
            * [s, 1, 1],
        )
        yield (
            side,
            "leg",
            np.array([(172, 666, 350), (269, 394, 135), (239, 103, 425), (230, 0, 356)], float)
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
