"""Re-open exported GLBs. Reject broken anatomy, weights, clip curves or key poses."""

import json

import numpy as np
import trimesh

from flockn.gltf_io import Model, deform, digest, unit


def tri_normal(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def validate(color, d):
    full = Model(d / f"{color}_master.glb", load_textures=False)
    mesh = Model(d / f"{color}.glb")
    old = full.clips()
    clips = mesh.clips()
    assert np.array_equal(mesh.ib, full.ib) and full.bones == mesh.bones and len(mesh.bones) == 60
    assert full.doc["nodes"] == mesh.doc["nodes"] and len(clips) == 5 and clips.keys() == old.keys()
    assert all(np.array_equal(clips[k], old[k]) for k in clips)
    for a, b in [
        ("Perch", "Perch"),
        ("Perch", "Launch"),
        ("Launch", "Fly"),
        ("Fly", "Fly"),
        ("Glide", "Glide"),
        ("Fly", "Land"),
        ("Land", "Perch"),
    ]:
        # ff32 numerical easing noise in otherwise matched first/last keys.
        assert np.allclose(clips[a][-1], clips[b][0], atol=0.0001)
    assert mesh.faces == 3000 and mesh.vertices < 3000 and len(mesh.prims) == 3
    chips = json.loads((d / f"{color}_parts.json").read_text())
    counts = []
    used = set()
    shapes = []
    weighted = 0
    assert sum(tile["sourceFaces"] for tile in chips.values()) == full.faces
    assert sum(tile["triangles"] for tile in chips.values()) == mesh.faces
    sidecar = []
    for i, channel in enumerate(["albedo", "normal"]):
        b = mesh.view(mesh.doc["images"][i]["bufferView"])
        assert b == (d / f"{color}_{channel}.png").read_bytes()
        sidecar.append(digest(b))
    assert len(mesh.doc["images"]) == 2
    albedo, normal = mesh.prims[0]["tex"], mesh.prims[0]["normal_tex"]
    assert albedo.shape == normal.shape
    for mi, q in enumerate(mesh.prims):
        assert q["tex"] is albedo and q["normal_tex"] is normal
        for key in ("p", "n", "uv", "w", "t", "j"):
            assert np.isfinite(q[key]).all()
        assert np.min(q["uv"]) >= 0 and np.max(q["uv"]) <= 1
        assert q["w"].min() >= 0 and np.allclose(q["w"].sum(1), 1)
        assert np.allclose(np.linalg.norm(q["n"], axis=1), 1.0)
        assert np.allclose(np.linalg.norm(q["t"][:, :3], axis=1), 1.0)
        assert np.max(abs(np.sum(q["t"][:, :3] * q["n"], axis=1))) < 1.0e-5
        assert not np.any(np.ptp(q["t"][q["f"], 3], axis=1))
        used.update(q["j"][q["w"] > 0].tolist())
        weighted += int(np.sum(q["w"][:, 1] > 0))
        for k in ["p", "n", "t", "j", "w", "uv", "f"]:
            shapes.append(q[k].tobytes())
        # glTF requires UV split vertices. Test closure and volume after welding by position.
        welded = trimesh.Trimesh(q["p"], q["f"])
        components = welded.split(only_watertight=False, repair=False)
        assert all(v.is_watertight and v.is_winding_consistent and v.volume > 0 for v in components)
        counts.append(len(components))
        labels = np.full(len(q["p"]), -1)
        material_parts = [(k, v) for k, v in chips.items() if v["material"] == mi]
        for i, (name, v) in enumerate(material_parts):
            sl = slice(v["first"], v["first"] + v["vertices"])
            labels[sl] = i
            j = q["j"][sl]
            w = q["w"][sl]
            influences = {mesh.bones[n] for n in j[w > 0]}
            if name.startswith("quill"):
                assert influences == {name}
            if name.startswith(("toes", "rear", "fan", "tail")):
                assert influences == {name[:-1]}
            if name == "jaw":
                assert influences == {"jaw"}
        assert np.min(labels) >= 0 and np.max(np.ptp(labels[q["f"]], axis=1)) == 0
    assert used == set(range(1, 60)) and sum(counts) == len(chips)
    wing = np.array([i for i, b in enumerate(mesh.bones) if b.startswith("quill")])
    flight = np.isin(mesh.prims[0]["j"][:, 0], wing)
    toes = np.isin(mesh.prims[1]["j"][:, 0], [mesh.bones.index(k) for k in ["toes_R", "rear_R"]])
    ref = mesh.prims[1]["p"][toes]
    refareas = [np.linalg.norm(tri_normal(q["p"], q["f"]), axis=1) for q in mesh.prims]
    drift = []
    branch = []
    results = {}
    for key, frames in clips.items():
        mins = []
        shrink = []
        grow = []
        normdot = []
        span = []
        grip = []
        for pose in frames:
            for i, q in enumerate(mesh.prims):
                p, n = deform(q, pose)
                f = q["f"]
                cross = tri_normal(p, f)
                area = np.linalg.norm(cross, axis=1)
                ratio = area / refareas[i]
                # A flipped patch points against its skinned vertex-normal field.
                dots = np.sum(unit(cross) * unit(np.sum(n[f], axis=1)), axis=1)
                assert np.isfinite(p).all() and np.isfinite(n).all() and area.min() > 0.0001
                mins.append(area.min() * 0.5)
                shrink.append(ratio.min())
                grow.append(ratio.max())
                normdot.append(dots.min())
                if i == 0:
                    span.append(float(np.ptp(p[flight, 0])))
                if i == 1:
                    grip.append(float(np.ptp(p[toes, 2])))
                    if key == "Perch":
                        drift.append(np.linalg.norm(p[toes] - ref, axis=1).max())
                        branch.append(np.hypot(p[toes, 1] + 24, p[toes, 2]).min())
        assert min(normdot) > 0 and min(shrink) > 0.2 and max(grow) < 2.1, (
            key,
            min(normdot),
            min(shrink),
            max(grow),
        )
        assert max(span) < 300 if key == "Perch" else max(span) > 870
        if key in ("Launch", "Land"):
            assert max(grip) > 100
        rng = lambda p: [round(float(min(p)), 4), round(float(max(p)), 4)]
        results[key] = {
            "keys": len(frames),
            "spanMM": rng(span),
            "toeApertureMM": rng(grip),
            "minAreaMM2": round(float(min(mins)), 5),
            "areaRatio": rng(shrink + grow),
            "minFaceVsSkinDot": round(float(min(normdot)), 4),
        }
    assert max(drift) < 0.01 and 23.5 < min(branch) < 24.4
    geometry = digest(b"".join(shapes))
    info = {
        "source": full.sha,
        "output": mesh.sha,
        "geometry": geometry,
        "albedo": sidecar[0],
        "normal": sidecar[1],
        "atlasSize": list(albedo.shape[:2]),
        "triangles": mesh.faces,
        "vertices": mesh.vertices,
        "bytes": (d / f"{color}.glb").stat().st_size,
        "blendedVertices": weighted,
        "bones": len(mesh.bones),
        "activeBones": len(used),
        "closedParts": sum(counts),
        "frames": sum(len(v) for v in clips.values()),
        "clips": results,
        "perchToeDriftMM": float(max(drift)),
        "perchToeMinVertexRadiusMM": float(min(branch)),
        "weightFallbacks": sum(v["weightFallbacks"] for v in chips.values()),
    }

    print(
        color,
        mesh.faces,
        "faces",
        len(used),
        "active joints",
        info["frames"],
        "keys",
        sum(counts),
        "closed parts",
        geometry[:12],
        flush=True,
    )
    return info
