"""Ship only retopology of the exact evaluated masters. Internal distances: millimetres."""

import build as adult
import numpy as np
from wings import sails

from flockn import dragon as baby
from flockn.gltf_io import Model

NAMES = ["Emberling", "BasaltDrake"]


def read(big, master):
    m = Model(master)
    sections = adult.sections(sails) if big else baby.sections()
    module = adult if big else baby
    start = [0] * len(m.prims)
    parts = {}
    raw = {}
    for k, v in sections:
        v = v.copy()
        if big:
            v[:, :, :3] *= 5.0
        i = module.material(k)
        q = m.prims[i]
        first = start[i]
        last = first + len(v)
        start[i] = last
        f = q["f"][first:last]
        # UV projection charts reorder faces within a section, but never mix sections.
        assert np.allclose(
            np.sort(q["p"][f].mean(1), axis=0), np.sort(v[:, :, :3].mean(1), axis=0), atol=0.001
        ), k
        parts[k] = (i, first, last)
        raw[k] = v
    assert start == [len(p["f"]) for p in m.prims]
    return m, parts, raw
