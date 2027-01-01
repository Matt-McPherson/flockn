"""Pip. Rest frame in mm. +Y up, -Z forward; +X camera side in the left-facing profile."""

import numpy as np

from flockn.anatomy import rgb, ring

SEED = 5717
S = 300 / 270
SIDES = (("R", 1), ("L", -1))
SKIN = rgb("886d66")
PINK = rgb("e2a99a")


def at(u, v, x=0.0):
    return np.stack(
        np.broadcast_arrays(
            x,
            (425.0 - np.asarray(v)) * S,
            (np.asarray(u) - 250.0) * S + np.clip((np.asarray(u) - 185.0) / 148.0, 0, 1) * 58,
        ),
        axis=-1,
    )


def uv(p):
    x, y, z = np.asarray(p).T
    w = z + 250 * S
    return (
        x,
        np.interp(w, [-200 * S, 185 * S, 333 * S + 58, 800 * S + 58], [-200, 185, 333, 800]),
        425 - y / S,
    )


FORE = ["shoulder", "elbow", "carpus", "frontPaw"]
HIND = ["thigh", "stifle", "hock", "rearPaw"]
FRONT = [at(125, 209, 37), at(153, 269, 37), at(154, 377, 37), at(150, 410, 37)]
REAR = [at(359, 203, 40), at(345, 272, 40), at(422, 345, 40), at(426, 410, 40)]
AXIS = {
    "hips": at(357, 203),
    "back": at(259, 205),
    "chest": at(160, 207),
    "neck": at(140, 173),
    "head": at(104, 92),
}
EAR = at(112, 78, 32)
TAIL = [
    at(u, v)
    for u, v in [
        (386, 191),
        (410, 189),
        (437, 177),
        (458, 159),
        (472, 136),
        (476, 112),
        (470, 88),
        (459, 74),
    ]
]


def port(game, rear=None, s=1):
    if rear is None:
        o = at(121.5, 132)
        rx, rz = 30.0, 30.5
        n = 24 if game else 48
    else:
        o = at(426, 406, s * 40) if rear else at(150, 406, s * 37)
        rx, rz = (8.0, 8.9) if rear else (8.65, 9.35)
        n = 12 if game else 24
    a, b = ring(n).T
    return o + np.column_stack([a * rx, a * 0, b * rz])


def base():
    rig = {"root": (None, np.zeros(3))}
    parent = "root"
    for k, v in AXIS.items():
        rig[k] = (parent, v)
        parent = k
    for side, s in SIDES:
        for parent, keys, path in [("chest", FORE, FRONT), ("hips", HIND, REAR)]:
            for k, v in zip(keys, path):
                rig[k + side] = (parent, v * np.array([s, 1, 1]))
                parent = k + side
    parent = "hips"
    for i, p in enumerate(TAIL):
        rig[f"tail{i}"] = (parent, p)
        parent = f"tail{i}"
    return rig
