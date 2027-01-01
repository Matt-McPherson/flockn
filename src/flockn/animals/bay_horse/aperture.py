"""Measure the visible eye from the exported GLB, in the moving head's frame (mm).

Skip lash and brow hairs deliberately: they must not mask a gap between the lids.
Test both actual blink sequences and the first and last pose, including look rotation.
"""

import numpy as np
from model.portrait import EYE, H, N, V

from flockn.gltf_io import Model, Rays, deform


def crop(q, side):
    p = (q["p"] * [side, 1, 1] - EYE) @ np.stack((H, V, N), axis=1)
    xyz = p[q["f"]]
    keep = (xyz.max(1) > [-39, -36, -2]).all(1) & (xyz.min(1) < [39, 36, 62]).all(1)
    k, f = np.unique(q["f"][keep], return_inverse=True)
    return {**{key: q[key][k] for key in ["p", "j", "w", "n"]}, "f": f.reshape(-1, 3)}


def run(rays, level, folder, side):
    glb = folder / ("BayHorse" + level + ".glb")
    mesh = Model(glb, load_textures=False)
    anim = mesh.clips()["Idle"]
    head = mesh.bones.index("head")
    names = [m["name"] for m in mesh.doc["materials"]]
    optics = ["Cornea", "Pigmented sclera"]
    parts = [
        crop(mesh.prims[names.index(n)], side)
        for n in optics + ["Burnished bay", "Bay face and nasal velvet", "Soft muzzle", "Tear film"]
        if n in names
    ]
    cap = mesh.prims[names.index("Cornea")]
    globe = mesh.prims[names.index("Pigmented sclera")]
    basis = np.stack((H, V, N), axis=1)
    local = lambda q: (q["p"][q["p"][:, 0] * side > 0] * [side, 1, 1] - EYE) @ basis
    span = np.ptp(local(cap), axis=0)[:2]
    depth = np.ptp(np.vstack((local(cap), local(globe)))[:, 2])
    assert abs(depth - 40.52) < 0.06 and np.allclose(span, [30.24, 24.69], atol=0.06)
    x, y = np.meshgrid(np.arange(-21.0, 21.01, 0.2), np.arange(-14.0, 14.01, 0.2))
    origin = np.c_[x.ravel(), y.ravel(), np.full(x.size, 55.0)]
    direction = np.broadcast_to([0.0, 0.0, -1.0], origin.shape)
    records = []
    for frame in [0, *range(65, 81), *range(235, 249), 300]:
        pose = anim[frame]
        back = np.linalg.inv(pose[head])
        surfaces = []
        for q in parts:
            p = deform(q, pose)[0] @ back[:3, :3].T + back[:3, 3]
            surfaces.append(((p * [side, 1, 1] - EYE) @ basis)[q["f"]])

        def visible(dx=0, dy=0):
            # Local H,V,N is left-handed for R and right-handed for L.
            axis = np.array([dx, dy, 1.0])
            axis /= np.linalg.norm(axis)
            front = []
            for tri in surfaces:
                a, b, c = tri.transpose(1, 0, 2)
                front.append(tri[np.cross(b - a, c - a) @ axis * side < 0])
            offsets = origin.copy()
            offsets[:, :2] += np.array([dx, dy]) * (55 - 25)
            ids, _, _ = rays.cast(
                np.concatenate(front), offsets, np.broadcast_to(-axis, direction.shape)
            )
            if not dx and not dy:
                assert (ids >= 0).all(), (frame, int(sum(ids == -1)))
            return ((ids >= 0) & (ids < len(front[0]) + len(front[1]))).reshape(x.shape)

        exposed = visible()
        span_xy = [round(float(np.ptp(t[exposed])), 2) if exposed.any() else 0 for t in [x, y]]
        records.append(
            dict(frame=frame, area_mm2=round(int(exposed.sum()) * 0.04, 2), span_mm=span_xy)
        )
        if frame in (72, 241, 242):
            records[-1]["angled_leaks"] = [
                round(int(visible(dx, dy).sum()) * 0.04, 2)
                for dx, dy in ((0.57, 0), (-0.57, 0), (0, 0.31), (0, -0.31))
            ]
            if any(records[-1]["angled_leaks"]):
                print("check oblique", frame, records[-1]["angled_leaks"])
    assert records[0]["area_mm2"] == records[-1]["area_mm2"]
    print(
        level,
        side,
        "cornea",
        span.round(3),
        "depth",
        round(depth, 3),
        "open",
        records[0],
        "closing",
        [(r["frame"], r["area_mm2"]) for r in records if r["frame"] in (69, 71, 72, 74, 241, 242)],
        flush=True,
    )
    return dict(
        level=level, side=side, digest=mesh.sha, cornea=span.tolist(), depth=depth, frames=records
    )


def check(folder):
    with Rays() as rays:
        checks = [run(rays, level, folder, s) for level in ["Game", "Master"] for s in [1, -1]]
    for result in checks:
        frames = {r["frame"]: r["area_mm2"] for r in result["frames"]}
        for closed in (72, 241, 242):
            assert frames[closed] == 0, (result["level"], result["side"], closed, frames[closed])
        assert not any(any(r.get("angled_leaks", [])) for r in result["frames"])
        assert frames[0] > frames[69] > frames[71] >= 0 and frames[0] > frames[74] > 0
