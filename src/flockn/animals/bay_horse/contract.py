"""Shared bay warmblood anatomy. millimetres; +Y up, -Z forward, R=+X."""

import numpy as np

SEED = 71301
SIDES = (("R", 1), ("L", -1))


def at(u, v, x=0):
    # pixels in art/review.png (1250x625), extended to face nearer camera
    return np.array([x, (568 - v) * 3.82, (u - 430) * 3.82], float)


AXIS = {
    "hips": at(554, 210),
    "back": at(429, 239),
    "chest": at(294, 231),
    "neck": at(279, 190),
    "crest": at(211, 111),
    "head": at(142, 76),
}
TAIL = at(630, 184)
FORE = ["shoulder", "elbow", "knee", "frontFet", "frontHoof"]
HIND = ["thigh", "stifle", "hock", "rearFet", "rearHoof"]
FRONT = [
    at(244, 266, 146),
    at(292, 319, 146),
    at(292, 430, 146),
    at(300, 514, 146),
    at(285, 545, 146),
]
REAR = [
    at(555, 210, 154),
    at(550, 314, 154),
    at(625, 405, 154),
    at(618, 514, 154),
    at(603, 545, 154),
]


def base():
    rig = {"root": (None, np.zeros(3))}
    p = "root"
    for k, v in AXIS.items():
        rig[k] = (p, v)
        p = k
    for side, s in SIDES:
        for parent, keys, path in [("chest", FORE, FRONT), ("hips", HIND, REAR)]:
            for k, v in zip(keys, path):
                rig[k + side] = (parent, v * np.array([s, 1.0, 1.0]))
                parent = k + side
    return rig
