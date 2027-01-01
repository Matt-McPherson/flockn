"""Re-open GLB and check keyed curves, sole vertices, sliding, face and silhouette."""

import json
from pathlib import Path

import motion
import numpy as np

from flockn.gltf_io import Model, deform, unit


def seam(model, a, b, expected, subset=None):
    """Check both sides of an intentionally split surface, with exported weights."""
    first, second = [
        next(model.prims[i] for i, m in enumerate(model.doc["materials"]) if m["name"] == label)
        for label in (a, b)
    ]
    if subset:
        # Intentional upper/lower canthus contact is not a material split.
        verts = np.unique(
            np.concatenate([second["f"][s["first"] : s["first"] + s["faces"]] for s in subset])
        )
        second = {k: second[k][verts] for k in ("p", "n", "j", "w")}
    common, idx, jdx = np.intersect1d(
        *[np.ascontiguousarray(q["p"]).view("V24").reshape(-1) for q in [first, second]],
        return_indices=True,
    )
    assert len(common) == expected, (a, b, len(common), expected)
    for attr in ("p", "n", "j", "w"):
        assert np.array_equal(first[attr][idx], second[attr][jdx]), (a, b, attr)
    return len(common)


def inspect(path, detail, full=False):
    model = Model(path, load_textures=False)
    clips = model.clips()
    assert list(clips) == list(motion.FRAMES)
    assert all("uri" not in a for a in model.doc["images"] + model.doc["buffers"])
    assert len(model.bones) == len(set(model.bones)) and len(model.bones) == 56
    assert (
        model.sha == detail["sha256"]
        and model.faces == detail["triangles"]
        and model.vertices == detail["vertices"]
    )
    known = set()
    stats = {
        "sha256": model.sha,
        "vertices": model.vertices,
        "triangles": model.faces,
        "joints": len(model.bones),
        "clips": {},
    }
    game = "Game" in path.name
    stats["limbusSeam"] = seam(model, "Cornea", "Pigmented sclera", 56 if game else 128)
    stats["tearSeam"] = seam(
        model,
        "Tear film",
        "Soft muzzle",
        2 * (23 if game else 43),
        [detail["sections"]["lower" + s] for s in "RL"],
    )
    for q in model.prims:
        assert np.isfinite(q["p"]).all() and np.allclose(
            np.linalg.norm(q["n"], axis=1), 1.0, atol=1e-5
        )
        assert np.allclose(q["w"].sum(1), 1.0, atol=1e-6) and q["w"].min() >= 0
        known.update(q["j"][q["w"] > 0].tolist())
        if q["uv"] is not None:
            assert np.isfinite(q["uv"]).all()
    assert known == set(range(1, len(model.bones))), set(range(1, len(model.bones))) - known
    hoof = model.prims[3]
    assert model.doc["materials"][3]["name"] == "Hoof wall"
    feet = [
        (k, i, np.where((hoof["j"][:, 0] == i) & (hoof["p"][:, 1] < 0.05))[0])
        for i, k in enumerate(model.bones)
        if "Hoof" in k
    ]
    assert len(feet) == 4 and all(len(rows) > 10 for k, i, rows in feet)
    body = model.prims[0]
    f = body["f"][: detail["sections"]["body"]["faces"]]
    for clip, poses in clips.items():
        assert np.allclose(poses[0], poses[-1], atol=1e-5) and len(poses) == motion.FRAMES[clip] + 1
        drift = 0.0
        height = 10**6
        clear = 1e6
        contact = 0
        datum = {}
        bad = 0
        minarea = np.inf
        badwhere = None
        for frame, pose in enumerate(poses):
            assert np.isfinite(pose).all()
            t = frame / (len(poses) - 1)
            p, n = deform(hoof, pose)
            height = min(height, float(p[:, 1].min()))
            for name, j, ix in feet:
                v = p[ix].copy()
                v[:, 2] -= motion.speed(clip) * 1000 * frame / motion.FPS
                if motion.stance(clip, t, name.startswith("rear"), name[-1]):
                    contact += 1
                    if name not in datum:
                        datum[name] = v
                    drift = max(drift, float(np.linalg.norm(v - datum[name], axis=1).max()))
                    assert abs(v[:, 1]).max() < 0.02, (clip, frame, name, v[:, 1].min())
                else:
                    datum.pop(name, None)
            for side in ["L", "R"]:
                a, b = [
                    (p[hoof["j"][:, 0] == j]).mean(0) for name, j, ix in feet if name.endswith(side)
                ]
                clear = min(clear, float(np.linalg.norm(a - b)))
            if not full or (clip == "Idle" and frame % 10):
                continue
            v, no = deform(body, pose)
            assert np.isfinite(v).all() and np.isfinite(no).all()
            a, b, c = v[f].transpose(1, 0, 2)
            area = np.cross(b - a, c - a)
            minarea = min(minarea, float(np.linalg.norm(area, axis=1).min()) * 0.5)
            dot = np.sum(unit(area) * unit(no[f].sum(1)), axis=1)
            if (dot < 0).sum() > bad:
                bad = int((dot < 0).sum())
                px = body["p"][f[dot.argmin(), 0]]
                badwhere = [frame, px.round(1).tolist()]
        record = {
            "samples": len(poses),
            "metresPerSecond": motion.speed(clip),
            "stanceSamples": contact,
            "slip_mm": round(drift, 5),
            "lowest_hoof_mm": round(height, 5),
            "minSameSideHoofSeparation_mm": round(clear, 1),
        }
        if full:
            record.update(
                minBodyArea=round(minarea, 6), maxBodyNormalDisagreements=bad, worst=badwhere
            )
        print(path.name, clip, record, flush=True)
        stats["clips"][clip] = record
        assert drift < 0.02 and height > -0.08 and clear > 170, (clip, drift, height, clear)
    return model, stats


if __name__ == "__main__":
    import argparse

    import aperture
    import contact
    import skin

    if not __debug__:
        raise RuntimeError("The checks require assertions enabled")
    parser = argparse.ArgumentParser(description="Verify the exported horse pair and animation.")
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also test moving skin, lids and muzzle (requires Node.js)",
    )
    args = parser.parse_args()
    pair = []
    for tier, count in [("Game", 41956), ("Master", 239446)]:
        path = args.folder / f"BayHorse{tier}.glb"
        m, _ = inspect(path, json.loads(path.with_suffix(".json").read_text()), args.full)
        assert m.faces == count
        pair.append(m)
        if args.full:
            skin.check(args.folder, tier)
            assert not contact.run(args.folder, tier)
    game, master = pair
    assert game.bones == master.bones and np.array_equal(game.ib, master.ib)
    a, b = game.clips(), master.clips()
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    if args.full:
        aperture.check(args.folder)
    print("Both meshes verified: matching bind matrices and motion.")
