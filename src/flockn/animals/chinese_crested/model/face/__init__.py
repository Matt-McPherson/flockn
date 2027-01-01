"""Pip: fitted head, eyes, eyelids, nose and upper neck."""

import dog
import numpy as np

from flockn import anatomy as a

from . import eyes, nose, skull
from .eyes import bones as bones
from .eyes import expression as expression


def parts(game):
    n = eyes.count(game)
    yield "skull", "skin", skull.skin(game, n)
    yield "rhinarium", "nose", nose.nose(game)
    lid, wet = eyes.lids(game)
    eye = eyes.globe(game)
    for k, s in dog.SIDES:
        yield "eye" + k, "eye", eye if s == 1 else a.mirror(eye)
        yield "orbit" + k, "skin", lid if s == 1 else a.mirror(lid)
        yield "waterline" + k, "film", wet if s == 1 else a.mirror(wet)


def weights(name, p):
    if name == "skull":
        x, u, v = dog.uv(p)
        w = np.maximum(a.smooth(132, 108, v), a.smooth(94, 73, u))
        return {"neck": 1.0 - w, "head": w}
    if name.startswith(("orbit", "waterline")):
        return eyes.weights(name[-1], p)
    return {"head": 1.0}
