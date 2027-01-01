"""Coppercap shared landmarks. Millimetres; facing -Z, Y up."""

import numpy as np

SEED = 99371
FPS = 30
FRAMES = {"Watch": 120, "Scuttle": 36, "Leap": 60}
BODY = np.array([0.0, 45.0, -20.0])
NECK = np.array([0.0, 44.0, 12.0])


def chains():
    # Hip, high knee, ankle, foot centre. Final pivot = lowest contact, exactly on ground.
    for side, s in [("R", 1), ("L", -1)]:
        for i, (hip, knee, ankle, foot) in enumerate(
            [
                [(31, 28, -33), (68, 51, -66), (72, 12, -99), (75, 0, -111)],
                [(30, 39, -24), (81, 61, -37), (105, 11, -50), (114, 0, -57)],
                [(30, 39, -11), (83, 62, 14), (111, 11, 24), (120, 0, 28)],
                [(22, 39, 0), (61, 65, 55), (77, 12, 94), (82, 0, 105)],
            ]
        ):
            yield side + str(i), np.array([hip, knee, ankle, foot], float) * [s, 1, 1]


def bones():
    rig = {"root": (None, np.zeros(3)), "thorax": ("root", BODY), "abdomen": ("thorax", NECK)}
    for tag, points in chains():
        parent = "thorax"
        for role, p in zip(["hip", "knee", "ankle", "foot"], points):
            rig[role + tag] = (parent, p)
            parent = role + tag
    return rig
