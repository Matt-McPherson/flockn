"""Check the exported dog in its posed frames, including continuity at the five cuts."""

import json

import dog
import motion
import numpy as np
from crossings import intersections
from scipy.spatial import cKDTree

from flockn.gltf_io import Model, Rays, deform, unit


def eyelids(m, poses, tags):
    from model.face.eyes import C, D, H, U

    basis = np.array([U, H, D]).T
    results = []
    x, y = np.meshgrid(np.arange(-10.0, 10.0, 0.13), np.arange(-9, 9, 0.13))
    xy = np.c_[x.ravel(), y.ravel()]
    with Rays() as rays:
        for s in [1, -1]:
            parts = []
            for key in ["eye", "film", "skin", "face"]:
                if key not in tags:
                    continue
                q = m.prims[tags.index(key)]
                p = (q["p"] * [s, 1, 1] - C) @ basis
                f = q["f"]
                cut = (p[f].min(1) < [19, 21, 32]).all(1) & (p[f].max(1) > [-19, -21, -6]).all(1)
                ix, inv = np.unique(f[cut], return_inverse=True)
                parts.append(
                    {**{k: q[k][ix] for k in ["p", "n", "w", "j"]}, "f": inv.reshape(-1, 3)}
                )
            for i in [0, 64, 65, 67, 68, 71, 223]:
                pose = poses[i]
                back = np.linalg.inv(pose[m.bones.index("head")])
                tris = []
                for q in parts:
                    p = deform(q, pose)[0] @ back[:3, :3].T + back[:3, 3]
                    tris.append(((p * [s, 1, 1] - C) @ basis)[q["f"]])

                def hits(dx, dy):
                    axis = unit(np.array([dx, dy, 1.0]))
                    front = []
                    for tri in tris:
                        a, b, c = tri.transpose(1, 0, 2)
                        front.append(tri[np.cross(b - a, c - a) @ axis * s < 0])
                    origin = np.c_[xy + np.array([dx, dy]) * 21, np.full(len(xy), 30.0)]
                    ids, _, _ = rays.cast(
                        np.concatenate(front), origin, np.broadcast_to(-axis, origin.shape)
                    )
                    return int(((ids >= 0) & (ids < len(front[0]))).sum())

                views = [(0, 0)] + (
                    [(-0.53, 0), (0.53, 0), (0, 0.4), (0, -0.4)] if i in (67, 68, 223) else []
                )
                results.append([s, i, [hits(*v) for v in views]])
    print("Cornea visible samples", results, flush=True)
    return results


def part(m, meta, name):
    rec = meta["sections"][name]
    prim = m.prims[meta["materials"].index(rec["material"])]
    i = rec["first"]
    ix, f = np.unique(prim["f"][i : i + rec["faces"]], return_inverse=True)
    return {**{k: prim[k][ix] for k in ["p", "n", "w", "j"]}, "f": f.reshape(-1, 3)}


def inspect(folder, tier, deep):
    meta = json.loads((folder / ("Pip" + tier + ".json")).read_text())
    m = Model(folder / ("Pip" + tier + ".glb"), load_textures=False)
    game = tier == "Game"
    assert (
        m.sha == meta["sha256"] and m.vertices == meta["vertices"] and m.faces == meta["triangles"]
    )
    assert all("uri" not in x for x in m.doc["images"] + m.doc["buffers"])
    assert len(set(m.bones)) == meta["bones"]
    print(tier, m.sha)
    clips = m.clips()
    assert list(clips) == list(motion.FRAMES)
    for q in m.prims:
        assert (
            np.allclose(q["w"].sum(1), 1.0) and np.all(q["w"] >= 0) and q["j"].max() < len(m.bones)
        )
        assert np.allclose(np.linalg.norm(q["n"], axis=1), 1.0) and np.isfinite(q["p"]).all()
        if q["uv"] is not None:
            f = q["f"]
            uv = q["uv"][f]
            area = np.linalg.det(uv[:, 1:] - uv[:, :1])
            assert np.all(area * q["t"][f[:, 0], 3] > 0)
    b = part(m, meta, "body")
    btree = cKDTree(b["p"])
    seams = 0
    feet = {}
    for rear, pre in [(False, "frontPaw"), (True, "rearPaw"), (None, "skull")]:
        for side, s in dog.SIDES:
            if rear is None and s < 0:
                continue
            port = dog.port(game, rear, s)
            k = pre + side if rear is not None else pre
            q = part(m, meta, k + "_skin" if rear is not None else k)
            a = btree.query_ball_point(port, 0.00005)
            d = cKDTree(q["p"]).query_ball_point(port, 0.00005)
            for i in range(len(port)):
                assert a[i] and d[i]
                for attr in ("p", "n", "w", "j"):
                    assert (b[attr][a[i]] == q[attr][d[i][0]]).all() and (
                        q[attr][d[i]] == q[attr][d[i][0]]
                    ).all(), (k, i, attr)
                seams += 1
            if rear is not None:
                parts = [part(m, meta, key) for key in meta["sections"] if key.startswith(k + "_")]
                assert all(
                    (p["j"][:, 0] == m.bones.index(k)).all() and (p["w"][:, 0] == 1).all()
                    for p in parts
                )
                feet[k] = np.unique(np.vstack([p["p"] for p in parts]), axis=0)
                assert abs(feet[k][:, 1].min()) < 0.001
    print("Exact seam vertices", seams)
    report = dict(
        sha256=m.sha,
        vertices=m.vertices,
        triangles=m.faces,
        bones=len(m.bones),
        seams=seams,
        clips={},
    )
    for key, poses in clips.items():
        n = motion.FRAMES[key]
        assert len(poses) == n + 1 and np.isfinite(poses).all() and np.allclose(poses[0], poses[-1])
        floor = 1e7
        slip = 0.0
        last = {}
        contacts = 0
        bad = 0
        where = None
        cross = []
        for i, pose in enumerate(poses):
            for k, p in feet.items():
                rear = k.startswith("rear")
                side = k[-1]
                t = i / n
                mat = pose[m.bones.index(k)]
                low = p @ mat[1, :3] + mat[1, 3]
                floor = min(floor, float(low.min()))
                if motion.period(key, t, rear, side)[2] > 0 or (
                    key == "PlayBow" and not rear and motion.step(key, t, rear, side)[0] > 0.0001
                ):
                    last.pop(k, None)
                    continue
                contacts += 1
                pos = mat[:3, 3] - [0, 0, motion.speed(key) * 1000 * i / motion.FPS]
                assert (
                    np.allclose(mat[:3, :3], np.eye(3), atol=1.0e-6) and abs(low.min()) < 0.002
                ), (key, k, i, low.min())
                slip = max(slip, float(np.linalg.norm(pos - last.setdefault(k, pos))))
            if not (game or deep) or key in ["Idle", "Listen"] and i % 15:
                continue
            v, norm = deform(b, pose)
            f = b["f"]
            a, u, c = v[f].transpose(1, 0, 2)
            face = np.cross(u - a, c - a)
            dot = (unit(face) * unit(norm[f].sum(1))).sum(1)
            if (dot <= 0).sum() > bad:
                bad = int((dot <= 0).sum())
                where = [i, b["p"][f[dot.argmin(), 0]].round(1).tolist()]
            if (
                deep
                and game
                and (
                    key in ("Walk", "Trot")
                    and i % 5 == 0
                    or key in ("Listen", "PlayBow")
                    and i in [30, 45, 65, 82, 114, 130]
                )
            ):
                pairs = intersections(v[f])
                if len(pairs):
                    cross.append((i, len(pairs), b["p"][f[pairs[0, 0], 0]].round(1).tolist()))
        rec = dict(
            samples=len(poses),
            floor=round(floor, 5),
            slip=round(slip, 5),
            contacts=contacts,
            reversed=bad,
            worst=where,
            crossings=cross,
        )
        print(key, rec, flush=True)
        report["clips"][key] = rec
        assert floor > -0.001 and slip < 0.002
        assert not bad and not cross, rec
    report["eye"] = eyelids(m, clips["Idle"], meta["materials"])
    assert all(not any(counts) for _, frame, counts in report["eye"] if frame in (67, 68, 223))
    return report, m
