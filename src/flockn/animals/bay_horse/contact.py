"""Read the exported skinned lid panels and check guard hair, lash and cornea clearance.
Deliberately skip the inside return of each rim which seats in the globe.
"""

import json

import numpy as np
from model.audit import intersections
from model.portrait import EYE

from flockn.gltf_io import Model, deform


def run(folder, level):
    tag = "BayHorse" + level
    meta = json.loads((folder / (tag + ".json")).read_bytes())
    m = Model(folder / (tag + ".glb"), load_textures=False)
    assert m.sha == meta["sha256"]
    game = level == "Game"
    N = 44 if game else 84
    hair = 120 if game else 400
    clips = m.clips()
    bad = []

    def get(part, side):
        s = meta["sections"][part + side]
        q = m.prims[
            ["coat", "velvet", "eye", "hoof", "dark", "hair", "globe", "meniscus"].index(
                s["material"]
            )
        ]
        i = s["first"]
        f = q["f"][i : i + s["faces"]]
        if part in ("lid", "lowerFilm"):
            # UV chart assignment reorders faces. Identify the exact inner
            # return at bind by its constructed radius, not the row number.
            r = np.linalg.norm(q["p"][f] - EYE * ([1, 1, 1] if side == "R" else [-1, 1, 1]), axis=2)
            inside = (abs(r - 24.3) < 0.001).any(1)
            assert inside.sum() == N
            f = f[~inside]
        ix, index = np.unique(f, return_inverse=True)
        return {**{k: q[k][ix] for k in ["p", "n", "j", "w"]}, "f": index.reshape(-1, 3)}

    for side in "RL":
        parts = {k: get(k, side) for k in ["eye", "lid", "lash", "lowerFilm", "lower", "whisker"]}
        for t in [0, 67, 69, 70, 71, 72, 74, 76, 80, 238, 240, 241, 242, 243, 245]:
            pose = clips["Idle"][t]
            data = {k: deform(q, pose)[0][q["f"]] for k, q in parts.items()}
            ext = {
                "upper": data["lid"],
                "lower": np.concatenate([data["lowerFilm"], data["lower"]]),
                "lash": data["lash"],
            }
            brow = data["whisker"][-hair:]
            for label, part in ext.items():
                # Pair crossings only; intentional rim overlap during closure is not tested.
                for other, surface in [("guard", brow), ("cornea", data["eye"])]:
                    if label == "lash" and other == "cornea":
                        continue
                    if surface.min(0).min(0)[1] > part.max(0).max(0)[1]:
                        continue
                    pairs = intersections(np.concatenate([part, surface]))
                    count = int(((pairs[:, 0] < len(part)) != (pairs[:, 1] < len(part))).sum())
                    if count:
                        bad.append((side, t, label, other, count))
    print(level, "contacts:", len(bad), bad[:8], flush=True)
    return bad
