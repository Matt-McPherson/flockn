"""Seeded BlockN assembly, surface shading, 4-weight skin and embedded animation."""

import argparse
import hashlib
import json
from pathlib import Path

import dragon as d
import hide
import motion
import numpy as np
import trimesh
from head import face
from scipy.spatial import cKDTree

from flockn.anatomy import mirror, smooth, unit
from flockn.binary import GLB
from flockn.gltf_io import linear

sha = lambda b: hashlib.sha256(b).hexdigest()

names = [
    "Basalt hide",
    "Worn keratin",
    "Amber iris",
    "Iron oxide patagium",
    "Muzzle",
    "Mouth lining",
]


def sections(sails):
    yield "core", d.core()
    yield "shields", d.coat()
    for k, v in d.fins():
        yield f"spike_{k}", v
    yield from face.build().items()
    for prefix, parts in [
        ("fore", d.limbs(False)),
        ("rear", d.limbs(True)),
        ("wing", sails.wing()),
    ]:
        for k, v in parts.items():
            yield prefix + "R_" + k, v
            yield prefix + "L_" + k, mirror(v)


def material(name):
    if name.startswith("eye_"):
        return 2
    if "tongue" in name or "palate" in name:
        return 5
    if name.startswith(("horn_", "spike_")) or any(
        key in name for key in ("claws", "fang", "_hook", "_barb", "jaw_horn")
    ):
        return 1
    if "_sail" in name:
        return 3
    if name.startswith(("jaw_", "head_")):
        return 4
    return 0


def make_scene(parts, rig, plan=None):
    meshes = []
    records = []
    metadata = {
        "name": "BasaltDrake",
        "seed": d.SEED,
        "unit_m": d.SCALE,
        "bind": {n: [p, o.tolist()] for n, (p, o) in rig.items()},
    }
    for i, (name, tri) in enumerate(parts):
        rows, ix = np.unique(tri.reshape(-1, 9), axis=0, return_inverse=True)
        p, n, c = np.split(rows, 3, axis=1)
        f = ix.reshape(-1, 3)
        pivot = (p.min(0) + p.max(0)) * 0.5
        meta = {
            "part": name,
            "material": names[material(name)],
            "sha256": sha(tri.round(7).astype("<f8").tobytes()),
        }
        if plan:
            record = plan["blocks"][i]
            assert record["parameters"] == meta
            p = p + (np.array(record["position"]) - pivot)
        mesh = trimesh.Trimesh(p, f, vertex_normals=n, process=False)
        assert (
            np.isfinite(tri).all()
            and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
            and mesh.area_faces.min() > 1e-7
        ), name
        if "_sail" not in name:
            welded = trimesh.Trimesh(p, f, process=True)
            assert welded.is_volume, name
        mesh.visual.vertex_colors = np.rint(np.clip(c, 0, 1) * 255).astype("u1")
        meshes.append((name, mesh))
        records.append(dict(position=pivot.tolist(), parameters=meta))
    return dict(metadata=metadata, blocks=records), meshes


def axial(p):
    # Locate a common station coordinate for skin, scales and scutes along the curved backbone.
    grid = np.linspace(0, len(d.TABLE) - 1, 841)
    spine = d.shape(grid)[:, :3]
    k = grid[cKDTree(spine).query(p)[1]]
    for _ in range(3):
        a = d.shape(k)
        dh = d.deriv(k)
        slope = unit(dh[:, :3])
        step = np.sum((p - a[:, :3]) * slope, axis=1) / np.maximum(
            np.linalg.norm(dh[:, :3], axis=1), 16
        )
        k = np.clip(k + np.clip(step, -0.34, 0.34), 0, len(d.TABLE) - 1)
    return k


def skin(name, p, rig, sails):
    keys = list(rig)
    w = np.zeros((len(p), len(rig)))

    def put(key, v=1):
        w[:, keys.index(key)] = v

    side = name[4:5]
    x, y, z = p.T
    if name.startswith(("head_", "eye_", "horn_")):
        put("head")
    elif name.startswith("jaw_"):
        put("jaw")
    elif name.startswith(("fore", "rear")):
        prefix = name[:4]
        if name.endswith(("paws", "claws")):
            put(prefix + "Paw" + side)
        else:
            toe = smooth(78, 15, y)
            if prefix == "rear":
                knee = smooth(186, 108, y - 0.14 * (z - 167))
                ankle = smooth(222, 311, z - 0.44 * (y - 85))
                put("rear" + side, (1 - knee) * (1 - toe))
                put("rearB" + side, knee * (1 - ankle) * (1 - toe))
                put("hock" + side, knee * ankle * (1 - toe))
            else:
                bend = smooth(184, 113, y - 0.25 * (abs(x) - 171))
                put("fore" + side, (1 - bend) * (1 - toe))
                put("foreB" + side, bend * (1 - toe))
            put(prefix + "Paw" + side, toe)
    elif name.startswith("wing"):
        q = np.column_stack([abs(x), y, z])
        k = name[6:]
        if hasattr(sails, "weights"):
            weights = sails.weights(k, q)
            assert (
                weights.shape == (len(q), 8)
                and np.allclose(weights.sum(1), 1)
                and weights.min() >= -1e-6
            )
            for b, v in zip(
                ["chest", "arm", "elbow", "wrist", "digit0", "digit1", "digit2", "digit3"],
                weights.T,
            ):
                put(b + side if b != "chest" else b, v)
        else:
            base = smooth(60, 96, abs(x))
            bend = smooth(91, 165, abs(x))
            fan = smooth(165, 230, abs(x))
            put("chest", 1 - base)
            put("arm" + side, base - bend)
            put("elbow" + side, bend - fan)
            put("wrist" + side, fan)
    else:
        k = axial(p)
        if name.startswith("spike_"):
            k[:] = float(name.split("_")[1])
        stations = motion.STATIONS
        spine = motion.SPINE
        for b, v in zip(spine, np.eye(len(spine))):
            put(b, np.interp(k, stations, v))
    joints = np.argsort(-w, axis=1, kind="stable")[:, :4]
    weights = np.maximum(0, np.take_along_axis(w, joints, axis=1))
    weights /= weights.sum(1, keepdims=True)
    joints[weights == 0] = 0
    assert np.isfinite(weights).all()
    return joints, weights


def group(parts, rig, sails):
    result = [[] for _ in names]
    table = {}
    for name, m in parts:
        mat = material(name)
        p = np.asarray(m.vertices)
        n = unit(m.vertex_normals)
        c = linear(m.visual.vertex_colors[:, :3])
        f = m.faces
        j, w = skin(name, p, rig, sails)
        # Planar charts per dominant face axis don't collapse at the rounded pole caps.
        a = np.argmax(abs(m.face_normals), axis=1)
        chart = a + 3 * (m.face_normals[np.arange(len(a)), a] < 0)
        if mat in (2, 5):
            chart[:] = 0
        for key in range(6):
            sub = f[chart == key]
            axis = key % 3
            if not len(sub):
                continue
            idx, inv = np.unique(sub, return_inverse=True)
            uv = p[idx][:, [(axis + 1) % 3, (axis + 2) % 3]] / [154, 97, 1, 508, 76, 1][mat]
            tangent = np.eye(3)[(axis + 1) % 3]
            normal = n[idx]
            tan = unit(tangent - normal * (normal @ tangent)[:, None])
            sign = np.full(len(idx), 1 if key < 3 else -1)
            result[mat].append(
                (
                    np.column_stack(
                        [p[idx] * d.SCALE, normal, c[idx], uv, j[idx], w[idx], tan, sign]
                    ),
                    inv.reshape(-1, 3),
                )
            )
        table[name] = len(f)
    meshes = []
    for chunks in result:
        v = []
        indices = []
        n = 0
        for rows, f in chunks:
            v.append(rows)
            indices.append(f + n)
            n += len(rows)
        meshes.append((np.vstack(v), np.vstack(indices).ravel()))
    return meshes, table


def export(meshes, rig, actions):
    g = GLB()
    doc = g.doc
    doc["asset"]["generator"] = "FlockN / Basalt Drake"
    bones = list(rig)
    nodes = []
    inv = []
    prims = []
    mats = []
    clips = []
    for i, (key, (parent, p)) in enumerate(rig.items()):
        offset = (p - (rig[parent][1] if parent else 0)) * d.SCALE
        nodes.append({"name": key, "translation": offset.tolist()})
        if parent:
            nodes[bones.index(parent)].setdefault("children", []).append(i)
        a = np.eye(4)
        a[3, :3] = -p * d.SCALE
        inv.append(a)
    nodes.append({"mesh": 0, "skin": 0, "name": "BasaltDrake"})
    doc.update(
        nodes=nodes,
        scenes=[{"nodes": [0, len(rig)]}],
        skins=[
            {
                "name": "DrakeRig",
                "skeleton": 0,
                "joints": list(range(len(rig))),
                "inverseBindMatrices": g.add(inv, "MAT4"),
            }
        ],
        meshes=[{"name": "BasaltDrake", "primitives": prims}],
        materials=mats,
        animations=clips,
        images=[{"bufferView": g.view(data), "mimeType": "image/png"} for data in hide.maps()],
        textures=[{"source": i} for i in range(4)],
    )
    for mat, (v, idx) in enumerate(meshes):
        pbr = {"metallicFactor": 0.0, "roughnessFactor": [0.62, 0.49, 0.16, 0.66, 0.59, 0.43][mat]}
        spec = {"name": names[mat], "pbrMetallicRoughness": pbr}
        if mat == 3:
            spec.update(doubleSided=True)
        attrs = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(v[:, 6:9], kind=34962),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat not in (2, 5):
            tex = 2 if mat == 3 else 0
            pbr["baseColorTexture"] = {"index": tex}
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
            attrs["TANGENT"] = g.add(v[:, 19:23], "VEC4", kind=34962)
            spec["normalTexture"] = {"index": tex + 1, "scale": [0.88, 0.22, 0, 0.58, 0.83, 0][mat]}
            if mat == 1:
                pbr["baseColorFactor"] = [1.0, 0.96, 0.9, 1.0]
        mats.append(spec)
        prims.append(
            {
                "attributes": attrs,
                "material": mat,
                "indices": g.add(idx, "SCALAR", "<u2" if len(v) < 65535 else "<u4", 34963),
            }
        )
    for name, (r, t) in actions.items():
        samplers = []
        channels = []
        time = g.add(np.arange(len(r)) / motion.FPS, "SCALAR", limits=True)
        for i in range(len(rig)):
            for path, data, kind in [
                ("rotation", r[:, i], "VEC4"),
                ("translation", t[:, i], "VEC3"),
            ]:
                if path == "translation" and bones[i] not in ("hips", "chest", "foreL", "foreR"):
                    continue
                if i == 0:
                    continue
                channels.append({"sampler": len(samplers), "target": {"node": i, "path": path}})
                samplers.append(
                    {"input": time, "output": g.add(data, kind), "interpolation": "LINEAR"}
                )
        clips.append({"name": name, "samplers": samplers, "channels": channels})
    return g.finish()


def build(out):
    from wings import sails

    out.mkdir(parents=True)
    rig = motion.bones()
    plan = make_scene(sections(sails), rig)[0]
    placements = out / "assembly.json"
    placements.write_text(json.dumps(plan, indent=2))
    rebuilt, parts = make_scene(sections(sails), rig, json.loads(placements.read_bytes()))
    assert rebuilt == plan
    meshes, details = group(parts, rig, sails)
    glb = export(meshes, rig, motion.animate(rig))
    report = dict(
        sha256=sha(glb),
        blocks=len(parts),
        bones=len(rig),
        vertices=sum(len(v) for v, f in meshes),
        triangles=sum(details.values()),
        clips=motion.CLIPS,
        sections=details,
    )
    (out / "build.json").write_text(json.dumps(report, indent=2))
    (out / "BasaltDrake.glb").write_bytes(glb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, required=True)
    build(parser.parse_args().o)
