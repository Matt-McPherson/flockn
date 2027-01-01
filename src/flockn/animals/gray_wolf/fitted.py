"""Additional attachment checks on Flint's physical exported vertices, in mm."""

import json

import dog
import numpy as np
from audit import part
from crossings import intersections
from head.eyes import count, layers
from scipy.spatial import cKDTree

from flockn.gltf_io import Model, deform


def unique(q):
    p, i, f = np.unique(q["p"], axis=0, return_index=True, return_inverse=True)
    return dict(p=p, f=f[q["f"]], **{k: q[k][i] for k in ("n", "j", "w")})


def inspect(folder, tier):
    meta = json.loads((folder / ("Flint" + tier + ".json")).read_text())
    m = Model(folder / ("Flint" + tier + ".glb"), load_textures=False)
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
        margin = pieces["lid" + side]
        d, row = cKDTree(margin["p"]).query(
            layers(tier == "Game")[0][3 * n : 4 * n] * [s, 1.0, 1.0]
        )
        assert d.max() < 0.0001 and len(set(row)) == n
        gap = 0.0
        for key, i in [
            ("Idle", 67),
            ("Idle", 68),
            ("Idle", 223),
            ("Listen", 29),
            ("Listen", 155),
            ("Howl", 90),
            ("Howl", 171),
        ]:
            pts = deform(margin, clips[key][i])[0][row]
            gap = max(gap, np.linalg.norm(pts - pts[(-np.arange(n)) % n], axis=1).max())
        # Two globally positioned metre-valued float32 rows are transformed
        # separately. Allow four ULPs at 1 m; ray checks measure actual leaks.
        assert gap < 4 * 1000 * np.spacing(np.float32(1.0)), gap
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
        mask = (u < 238) & (v > 166) & (v < 313) if partname == "chest" else (v >= 96) & (u > 65)
        which = f[mask[f].any(1)]
        cut, inv = np.unique(which, return_inverse=True)
        region = {k: patch[k][cut] for k in ("p", "n", "j", "w")}
        for key, indices in [
            ("Listen", [45, 132]),
            ("Howl", [98, 170]),
            ("Walk", [1, 10, 20, 32]),
            ("Trot", [0, 7, 8, 22]),
        ]:
            for i in indices:
                p, n = deform(region, clips[key][i])
                tri = p[inv.reshape(-1, 3)]
                hits = intersections(tri)
                assert not len(hits), (partname, key, i, len(hits), tri[hits[0, 0], 0])
        print(partname, "12 sampled poses, no crossings", flush=True)
    for name in ["skull", "upperLip", "palate", "mandible", "lowerLip", "oralFloor", "tail"]:
        q = unique(pieces[name])
        f = q["f"]
        min_dot = 1.0
        for key, indices in [
            ("Howl", [45, 65, 80, 90, 98, 120, 170, 195, 220, 240]),
            ("Listen", [45, 130]),
            ("Trot", [2, 8, 12, 17]),
        ]:
            for i in indices:
                p, n = deform(q, clips[key][i])
                a, b, c = p[f].transpose(1, 0, 2)
                face = np.cross(b - a, c - a)
                dot = np.sum(face * n[f].mean(1), axis=1) / np.linalg.norm(face, axis=1)
                min_dot = min(min_dot, dot.min())
        print(name, "min dot", round(float(min_dot), 5))
        assert min_dot > 0
    for name, other in [
        ("skull", "upperLip"),
        ("skull", "palate"),
        ("mandible", "lowerLip"),
        ("lidL", "orbitL"),
        ("waterlineR", "lidR"),
    ]:
        a = unique(pieces[name])
        b = unique(pieces[other])
        d, ix = cKDTree(a["p"]).query(b["p"])
        edge = d < 1e-6
        assert edge.any()
        diff = max(
            np.linalg.norm(deform(a, pose)[0][ix[edge]] - deform(b, pose)[0][edge], axis=1).max()
            for pose in clips["Howl"][::20]
        )
        print(name, other, edge.sum(), "moving seam delta mm", diff)
        assert diff < 0.0001
    print("OK", tier, flush=True)
