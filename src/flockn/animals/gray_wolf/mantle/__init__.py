"""Flint: continuous winter mantle and the separately seated brush."""

from functools import lru_cache

import numpy as np
from dog import FORE, HIND, SIDES, uv
from scipy.spatial import cKDTree

from flockn import anatomy as a

from . import brush, cage, stations
from .pelage import coat, nape
from .sculpt import sculpt


@lru_cache(maxsize=2)
def shape(game):
    p, q, limb = stations.build(game)
    p, n, pad = sculpt(p, q)
    return p, q, n, coat(p, pad), limb


def parts(game):
    p, q, n, col, _ = shape(game)
    yield "body", "coat", a.surface(p, cage.triangulate(p, q), col, n)
    yield "tail", "coat", brush.surface(game)


def bones():
    return {}


@lru_cache(maxsize=1)
def attachments():
    # Cage-painted field, looked up after seam splits/triangle expansion.
    pts, data = zip(*[(shape(g)[0], shape(g)[4]) for g in (True, False)])
    return cKDTree(np.vstack(pts)), np.clip(np.concatenate(data), 0, 1)


def weights(name, p):
    p = np.asarray(p, dtype=float)
    if name == "tail":
        return brush.weights(p)
    x, u, v = uv(p)
    tree, influence = attachments()
    limb = influence[tree.query(p)[1]]
    # The control rows converge to <2 mm in the armpit. Stretch the blend
    # over the inner radius and lower ribs, approximately transverse to the
    # shoulder's swing, rather than shearing those convergent rows apart.
    web = (
        a.smooth(148, 186, u)
        * a.smooth(277, 228, u)
        * a.smooth(156, 215, v)
        * a.smooth(310, 275, v)
        * a.smooth(146, 76, abs(x))
    )
    carry = a.smooth(207, 293, v + 0.35 * (u - 180)) * a.smooth(287, 212, u)
    limb = limb + web * (carry - limb)
    limb *= a.smooth(0, 22, abs(x))
    neck = a.smooth(71, 0.01, nape(u, v))
    back = a.smooth(194, 288, u)
    hip = a.smooth(288, 371, u)
    spine = 1 - limb
    out = dict(
        neck=neck * spine,
        chest=(1 - neck) * (1 - back) * spine,
        back=(1 - neck) * (back - hip) * spine,
        hips=(1 - neck) * hip * spine,
    )
    for rear in (False, True):
        if rear:
            spread = 29 + 0.44 * np.clip(u - 368, 0, 70)
            knee = a.smooth(232 - spread, 232 + spread, v)
            heel = a.smooth(288, 337, v + 0.25 * (u - 455))
            paw = a.smooth(349, 368.9, v)
        else:
            knee = a.smooth(205, 273, v)
            heel = a.smooth(312, 355, v)
            paw = a.smooth(351, 368.9, v)
        for side, sign in SIDES:
            f = limb * ((u > 277) == rear) * (x * sign > 0)
            for k, w in zip(
                HIND if rear else FORE,
                (1 - knee, knee * (1 - heel), knee * heel * (1 - paw), knee * heel * paw),
            ):
                out[k + side] = w * f
    total = sum(out.values())
    return {key: val / total for key, val in out.items()}
