"""Emberling: procedural anatomy, 4-weight skin and embedded animation."""

import io

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from flockn.anatomy import mirror, smooth, unit
from flockn.binary import GLB
from flockn.gltf_io import linear

from . import body as d
from . import face, motion, sails

names = ["Lagoon", "Ivory", "Amber", "Sunset", "Scutes"]


def sections():
    yield "core", d.core()
    yield "leaf", d.brush()
    yield "shields", d.flanks()
    for k, v in d.fins():
        yield f"spike_{k}", v
    for k, v in face.build().items():
        v[:, :, :3] = motion.portrait(v[:, :, :3])
        yield k, v
    right = motion.eyelid()
    yield "lidR", right
    yield "lidL", mirror(right)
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
    if name.startswith("horn_") or "claws" in name or "fang" in name or "_hook" in name:
        return 1
    if "_sail" in name or name in ("head_fin", "leaf"):
        return 3
    if name.startswith("jaw_"):
        return 4
    return 0


def axial(p):
    # Locate a common station coordinate for skin, scales and scutes along the curved backbone.
    grid = np.linspace(0, len(d.TABLE) - 1, 841)
    spine = d.shape(grid)[:, :3]
    k = grid[cKDTree(spine).query(p)[1]]
    for _ in range(3):
        a = d.shape(k)
        dh = d.shape.derivative()(k)
        tilt = np.deg2rad(a[:, 5])
        long = unit(dh[:, [0, 2]])
        slope = np.column_stack(
            [long[:, 0] * np.cos(tilt), -np.sin(tilt), long[:, 1] * np.cos(tilt)]
        )
        step = np.sum((p - a[:, :3]) * slope, axis=1) / np.maximum(
            np.linalg.norm(dh[:, :3], axis=1), 16
        )
        k = np.clip(k + np.clip(step, -0.66, 0.66), 0, 28)
    return k


def skin(name, p, rig):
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
    elif name.startswith("lid"):
        put(name)
    elif name.startswith(("fore", "rear")):
        prefix = name[:4]
        elbow = rig[prefix + "B" + side][1][1]
        lower = smooth(elbow + 23, elbow - 21, y)
        toe = smooth(57, 12, y)
        if name.endswith(("paws", "claws")):
            toe = 1.0
            lower = 1.0
        put(prefix + side, 1 - lower)
        put(prefix + "B" + side, lower - toe)
        put(prefix + "Paw" + side, toe)
    elif name.startswith("wing"):
        q = np.column_stack([abs(x), y, z])
        k = name[6:]
        weights = sails.weights(k, q)
        assert (
            weights.shape == (len(q), 8)
            and np.allclose(weights.sum(1), 1)
            and weights.min() >= -1e-6
        )
        for b, v in zip(
            ["chest", "arm", "elbow", "wrist", "digit0", "digit1", "digit2", "digit3"], weights.T
        ):
            put(b + side if b != "chest" else b, v)
    else:
        k = axial(p)
        if name.startswith("spike_"):
            k[:] = float(name.split("_")[1])
        stations = [1.35, 3.65, 5.85, 8.55, *motion.RAILS]
        spine = ["head", "neck", "throat", "chest", "hips", *[f"tail{i}" for i in range(7)]]
        for b, v in zip(spine, np.eye(len(spine))):
            put(b, np.interp(k, stations, v))
    joints = np.argsort(-w, axis=1, kind="stable")[:, :4]
    weights = np.maximum(0, np.take_along_axis(w, joints, axis=1))
    weights /= weights.sum(1, keepdims=True)
    joints[weights == 0] = 0
    assert np.isfinite(weights).all()
    return joints, weights


def paint(sail):
    rng = np.random.default_rng(d.SEED)
    n = 512

    def noise(r):
        value = gaussian_filter(rng.normal(size=(n, n)), r, mode="wrap")
        return value / value.std()

    y, x = np.mgrid[0:n, 0:n] / n
    clouds = noise(17)
    strokes = noise((3, 7))
    paper = noise(0.65)
    if sail:
        threads = (
            np.maximum(0, np.cos(2 * np.pi * (28 * x + 7 * y) + clouds * 1.2 + strokes * 0.27))
            ** 13
        )
        height = 245 + 5 * clouds + 3 * paper + 4 * strokes - threads * 11
    else:
        # Staggered small scale rims, lightly broken by irregular pigment and brush marks.
        a = x * 18 + clouds * 0.06
        b = y * 22 + 0.05 * strokes
        curve = b + 0.205 * np.cos(2 * np.pi * (a + np.floor(b + 0.5) * 0.5))
        height = (
            244
            + 4 * clouds
            + 3 * strokes
            + 3 * paper
            - 12 * np.exp(-(((curve + 0.5) % 1 - 0.5) ** 2) / 0.0025)
        )
    pixels = np.stack([height, height, height], axis=2).clip(0, 255).round().astype("u1")
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


def group(rig):
    result = [[] for _ in names]
    for name, tri in sections():
        mat = material(name)
        rows, ix = np.unique(tri.reshape(-1, 9), axis=0, return_inverse=True)
        p, n, c = np.split(rows, 3, axis=1)
        f = ix.reshape(-1, 3)
        c = linear(np.rint(np.clip(c, 0, 1) * 255).astype("u1"))
        m = trimesh.Trimesh(p, f, process=False)
        j, w = skin(name, p, rig)
        # Planar charts per dominant face axis don't collapse at the rounded pole caps.
        a = np.argmax(abs(m.face_normals), axis=1)
        if mat in (1, 2):
            a[:] = 0
        for axis in range(3):
            sub = f[a == axis]
            if not len(sub):
                continue
            idx, inv = np.unique(sub, return_inverse=True)
            uv = p[idx][:, [(axis + 1) % 3, (axis + 2) % 3]] / (260 if mat == 3 else 158)
            result[mat].append(
                (
                    np.column_stack([p[idx] / 1000, n[idx], c[idx], uv, j[idx], w[idx]]),
                    inv.reshape(-1, 3),
                )
            )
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
    return meshes


def export(meshes, rig, actions):
    g = GLB()
    doc = g.doc
    doc["asset"]["generator"] = "FlockN / Emberling"
    bones = list(rig)
    nodes = []
    inv = []
    prims = []
    mats = []
    clips = []
    for i, (key, (parent, p)) in enumerate(rig.items()):
        offset = (p - (rig[parent][1] if parent else 0)) * 0.001
        nodes.append({"name": key, "translation": offset.tolist()})
        if parent:
            nodes[bones.index(parent)].setdefault("children", []).append(i)
        a = np.eye(4)
        a[3, :3] = -p * 0.001
        inv.append(a)
    nodes.append({"mesh": 0, "skin": 0, "name": "Emberling"})
    doc.update(
        nodes=nodes,
        scenes=[{"nodes": [0, len(rig)]}],
        skins=[
            {
                "name": "EmberlingRig",
                "skeleton": 0,
                "joints": list(range(len(rig))),
                "inverseBindMatrices": g.add(inv, "MAT4"),
            }
        ],
        meshes=[{"name": "Emberling", "primitives": prims}],
        materials=mats,
        animations=clips,
        images=[{"bufferView": g.view(paint(i)), "mimeType": "image/png"} for i in (False, True)],
        textures=[{"source": 0}, {"source": 1}],
    )
    for mat, (v, idx) in enumerate(meshes):
        pbr = {"metallicFactor": 0.0, "roughnessFactor": [0.71, 0.53, 0.18, 0.74, 0.76][mat]}
        spec = {"name": names[mat], "pbrMetallicRoughness": pbr}
        if mat == 3:
            pbr["baseColorFactor"] = [1.0, 0.68, 0.45, 1.0]
            spec.update(doubleSided=True, emissiveFactor=[0.118, 0.012, 0.001])
        attrs = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(v[:, 6:9], kind=34962),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat not in (1, 2):
            pbr["baseColorTexture"] = {"index": int(mat == 3)}
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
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


def build_dragon():
    """Return the complete textured, animated Emberling GLB as bytes."""
    rig = motion.bones()
    return export(group(rig), rig, motion.animate(rig))
