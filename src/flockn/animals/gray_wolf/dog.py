"""Flint. Rest frame mm, +Y up, -Z forward. u,v are side-view landmarks; x lateral mm."""

import numpy as np

from flockn.anatomy import rgb, ring

SEED = 9203
S = 2.70
SIDES = (("R", 1), ("L", -1))
SKIN = rgb("998572")
PINK = rgb("cdbda7")


def at(u, v, x=0.0):
    return np.stack(
        np.broadcast_arrays(
            x,
            (394.0 - np.asarray(v)) * S,
            (np.asarray(u) - 273.0) * S + np.clip((np.asarray(u) - 210.0) / 150.0, 0, 1) * 90,
        ),
        axis=-1,
    )


def uv(p):
    x, y, z = np.asarray(p).T
    w = z + 273 * S
    return (
        x,
        np.interp(w, [-200 * S, 210 * S, 360 * S + 90, 800 * S + 90], [-200, 210, 360, 800]),
        394 - y / S,
    )


FORE = ["shoulder", "elbow", "carpus", "frontPaw"]
HIND = ["thigh", "stifle", "hock", "rearPaw"]
FRONT = [at(154, 171, 74), at(196, 231, 74), at(185, 340, 74), at(173, 377, 74)]
REAR = [at(397, 148, 83), at(373, 231, 83), at(455, 315, 83), at(449, 377, 83)]
AXIS = {
    "hips": at(397, 148),
    "back": at(292, 143),
    "chest": at(195, 153),
    "neck": at(155, 128),
    "head": at(103, 87),
}
EAR = at(94, 51, 84)
JAW = at(87, 94)
TAIL = [
    at(u, v)
    for u, v in [
        (420, 132),
        (444, 152),
        (457, 180),
        (467, 210),
        (477, 241),
        (485, 272),
        (490, 301),
        (491, 329),
    ]
]


def port(game, rear=None, s=1):
    if rear is None:
        a, b = ring(32 if game else 64).T
        return at(125.0 + 33 * b, 105.0 - 48 * b, 130.0 * a)
    else:
        o = at(451, 369, s * 83) if rear else at(176, 369, s * 74)
        rx, rz = (32.0, 33.0) if rear else (34.0, 36.0)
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


def collar(p):
    from flockn.anatomy import grad

    x, u, v = uv(p)
    return grad(
        v, 57, "52483e", 80, "6b5d53", 101, "928273", 121, "ae9980", 142, "cbb699", 153, "d5c3a6"
    )
