"""Flint's head. World-space positions and joints in millimetres."""

import dog
import numpy as np
from scipy.spatial import cKDTree

from flockn import anatomy as a

from . import eyes, jaw, nose, skull
from .eyes import expression as expression


def parts(game):
    outer, upper, inside = skull.skin(game, eyes.count(game))
    orbit, lid, wet = eyes.lids(game)
    cornea = eyes.globe(game)
    # Share cut normals with the brow shell, preserving fixed edge weights.
    boundary = skull.sample(skull.rim(eyes.count(game)))[0]
    tree = cKDTree(boundary)
    i = [cKDTree(shell[:, :, :3].reshape(-1, 3)).query(boundary)[1] for shell in (outer, orbit)]
    shared = a.unit(outer.reshape(-1, 9)[i[0], 3:6] + orbit.reshape(-1, 9)[i[1], 3:6])
    for shell in (outer, orbit):
        d, ix = tree.query(shell[:, :, :3] * [1.0, 1.0, 1.0])
        edge = d < 1.0e-7
        shell[edge, 3:6] = shared[ix[edge]]
    d, ix = tree.query(outer[:, :, :3] * [-1.0, 1.0, 1.0])
    edge = d < 1.0e-7
    outer[edge, 3:6] = shared[ix[edge]] * [-1, 1, 1]
    yield "skull", "coat", outer
    yield "upperLip", "skin", upper
    yield "palate", "dark", inside
    yield "rhinarium", "nose", nose.nose(game)
    yield "vibrissae", "whisker", skull.whiskers(game)
    for k, s in dog.SIDES:
        for name, mat, t in [
            ("eye", "eye", cornea),
            ("orbit", "coat", orbit),
            ("lid", "skin", lid),
            ("waterline", "film", wet),
        ]:
            yield name + k, mat, t if s > 0 else a.mirror(t)
    yield from jaw.parts(game)


def bones():
    return {"jaw": ("head", dog.JAW), **eyes.bones()}


def weights(name, p):
    if name in ("skull", "upperLip", "palate"):
        x, u, v = dog.uv(p)
        depth = ((125 - u) * 48 + (105 - v) * 33) / np.hypot(48, 33)
        h = a.smooth(0.00001, 23, depth)
        w = 0.51 * a.smooth(61, 72, u) * a.smooth(90, 72, u) * a.smooth(99, 118, v) * h
        return {"neck": 1.0 - h, "head": h - w, "jaw": w}
    if name.startswith(("orbit", "lid", "waterline")):
        return eyes.weights(name[-1], p)
    if name in ("mandible", "oralFloor", "lowerLip", "lowerTeeth", "tongue"):
        return jaw.weights(name, p)
    return {"head": 1.0}
