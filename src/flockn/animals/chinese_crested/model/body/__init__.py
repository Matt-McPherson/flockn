"""Pip, bare body profile. Centimetre-scale anatomy specified in millimetres."""

from functools import lru_cache

import numpy as np
from dog import FORE, HIND, SIDES, TAIL, uv
from scipy.spatial import cKDTree

from flockn import anatomy as a

from . import cage, stations
from .sculpt import sculpt


@lru_cache(maxsize=2)
def shape(game):
    p, q, limb = stations.build(game)
    p, n, col = sculpt(p, q, game)
    return p, q, n, col, limb


def parts(game):
    p, q, n, col, _ = shape(game)
    yield "body", "skin", a.surface(p, cage.triangulate(p, q), col, n)


def bones():
    return {}


@lru_cache(maxsize=1)
def attachments():
    # Lookup survives splitting, reordering, and precision conversion by the exporter.
    pts, data = zip(*[(shape(g)[0], shape(g)[4]) for g in (True, False)])
    return cKDTree(np.vstack(pts)), np.concatenate(data)


def tail_profile(p):
    """Nearest longitudinal parameter along the joint chain, including the hook."""
    best, s = np.full(len(p), np.inf), np.zeros(len(p))
    for i, (start, end) in enumerate(zip(TAIL, TAIL[1:])):
        d = end - start
        f = np.clip((p - start) @ d / (d @ d), 0, 1)
        distance = np.sum((p - start - f[:, None] * d) ** 2, axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        s[closer] = i + f[closer]
    return s


def weights(name, p):
    p = np.asarray(p, dtype=float)
    x, u, v = uv(p)
    tree, influence = attachments()
    limb = influence[tree.query(p)[1]] * a.smooth(0.0, 12.0, abs(x))
    move = a.smooth(386, 408, u) * a.smooth(27, 10, abs(x)) * a.smooth(215, 198, v)
    tail = np.where(move > 0)[0]
    station = tail_profile(p[tail])
    spine = (1 - limb) * (1 - move)
    neck = a.smooth(211, 143, v + 0.54 * (u - 132))
    back = a.smooth(170, 252, u)
    hip = a.smooth(252, 335, u)
    out = dict(
        neck=neck * spine,
        chest=(1 - neck) * (1 - back) * spine,
        back=(1 - neck) * (back - hip) * spine,
        hips=(1 - neck) * hip * spine,
    )
    for rear in (False, True):
        if rear:
            # Stifle sits at the cranial edge. Spread compression across the
            # heavy posterior muscles while letting the kneecap bend locally.
            spread = 21 + 0.56 * np.clip(u - 346, 0, 55)
            knee = a.smooth(272 - spread, 272 + spread, v)
            heel = a.smooth(325, 365, v + 0.25 * (u - 422))
            paw = a.smooth(383, 405, v)
        else:
            knee = a.smooth(247, 291, v)
            heel = a.smooth(361, 393, v)
            paw = a.smooth(388, 405, v)
        for side, sign in SIDES:
            f = limb * ((u > 250) == rear) * (x * sign > 0)
            for k, w in zip(
                HIND if rear else FORE,
                (1 - knee, knee * (1 - heel), knee * heel * (1 - paw), knee * heel * paw),
            ):
                out[k + side] = w * f
    left = move[tail] * (1 - limb[tail])
    for i in range(len(TAIL)):
        right = (
            move[tail] * (1 - limb[tail]) * a.smooth(i + 0.3, i + 1.7, station)
            if i + 1 < len(TAIL)
            else np.zeros_like(left)
        )
        w = np.zeros(len(p))
        w[tail] = left - right
        out["tail" + str(i)] = w
        left = right
    total = sum(out.values())
    return {key: val / total for key, val in out.items()}
