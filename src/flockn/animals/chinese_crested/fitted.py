"""Additional attachment checks on Pip's physical exported vertices, in mm."""

import json

import dog
import numpy as np
from audit import part
from crossings import intersections
from model.face.eyes import count, layers
from scipy.spatial import cKDTree

from flockn.gltf_io import Model, deform


def unique(q):
    p, i, f = np.unique(q["p"], axis=0, return_index=True, return_inverse=True)
    return dict(p=p, f=f[q["f"]], **{k: q[k][i] for k in ("n", "j", "w")})


def inspect(folder, tier):
    meta = json.loads((folder / ("Pip" + tier + ".json")).read_text())
    m = Model(folder / ("Pip" + tier + ".glb"), load_textures=False)
    assert m.sha == meta["sha256"]
    print(tier, m.sha, flush=True)
    clips = m.clips()
    head = m.bones.index("head")
    pieces = {k: part(m, meta, k) for k in meta["sections"]}
    skull = unique(pieces["skull"])
    tree = cKDTree(skull["p"])
    for side, s in dog.SIDES:
        eye = pieces["eye" + side]
        orbit = pieces["orbit" + side]
        ear = unique(pieces["ear" + side])
        assert (eye["j"][:, 0] == head).all() and (eye["w"][:, 0] == 1).all()
        d, ix = tree.query(orbit["p"])
        edge = d < 1e-6
        for k in ("n", "w", "j"):
            assert np.array_equal(orbit[k][edge], skull[k][ix[edge]])
        n = count(tier == "Game")
        assert len(set(ix[edge])) == n
        # Export groups triangles by UV chart, not the original ring order.
        d, row = cKDTree(orbit["p"]).query(layers(tier == "Game")[0][3 * n : 4 * n] * [s, 1.0, 1.0])
        assert d.max() < 0.0001 and len(set(row)) == n
        gap = 0.0
        for key, i in [
            ("Idle", 67),
            ("Idle", 68),
            ("Idle", 223),
            ("Listen", 29),
            ("Listen", 155),
            ("PlayBow", 36),
            ("PlayBow", 141),
        ]:
            pts = deform(orbit, clips[key][i])[0][row]
            gap = max(gap, np.linalg.norm(pts - pts[(-np.arange(n)) % n], axis=1).max())
        assert gap < 0.0001, gap
        # A closed pinna is inserted into the side of the skull. Confirm that
        # the fixed, deeply inserted points are carried by the head alone.
        q = ear["p"]
        d, ix = tree.query(q)
        depth = np.einsum("ij,ij->i", q - skull["p"][ix], skull["n"][ix])
        anchors = (depth < -3.0) & (ear["w"][:, 0] == 1) & (ear["j"][:, 0] == head)
        assert anchors.sum() > 8, anchors.sum()
        print(
            side,
            "fixed ear anchors",
            anchors.sum(),
            "orbital rim",
            n,
            "max closed row gap (mm)",
            gap,
            flush=True,
        )
    # Body-to-leg transition and the newly shaped throat at reach extremes.
    body = unique(pieces["body"])
    for partname, patch in [("chest", body), ("throat", skull)]:
        x, u, v = dog.uv(patch["p"])
        f = patch["f"]
        mask = (u < 226) & (v > 175) & (v < 313) if partname == "chest" else (v >= 96) & (u > 65)
        which = f[mask[f].any(1)]
        cut, inv = np.unique(which, return_inverse=True)
        region = {k: patch[k][cut] for k in ("p", "n", "j", "w")}
        for key, indices in [
            ("Listen", [45, 132]),
            ("PlayBow", [72, 140]),
            ("Walk", [1, 10, 20, 32]),
            ("Trot", [0, 6, 15, 22]),
        ]:
            for i in indices:
                p, n = deform(region, clips[key][i])
                tri = p[inv.reshape(-1, 3)]
                hits = intersections(tri)
                assert not len(hits), (partname, key, i, len(hits), tri[hits[0, 0], 0])
        print(partname, "12 sampled poses, no crossings", flush=True)
    print("OK", tier, flush=True)
