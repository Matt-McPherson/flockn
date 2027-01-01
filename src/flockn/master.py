"""Generate one indexed high-detail master with a semantic section table."""

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from . import parrot
from .binary import GLB
from .perform import FPS, bake
from .pinions import SIDES, TILT, H, tail, wing


def skeleton(pivots, w, t):
    d = {k.replace(".", "_"): np.array(v, dtype=float) for k, v in pivots.items()}
    n = {
        "root": (None, np.zeros(3)),
        "body": ("root", d["body"]),
        "neck": ("body", d["neck"]),
        "head": ("neck", d["head"]),
        "jaw": ("head", d["jaw"]),
    }
    for lr, _ in SIDES:
        n["leg_" + lr] = ("body", d["leg_" + lr])
        n["foot_" + lr] = ("leg_" + lr, d["foot_" + lr])
        for digit in ("toes", "rear"):
            n[digit + "_" + lr] = ("foot_" + lr, d["foot_" + lr] + [0, -6, -4])
    n.update(t)
    n.update(w)
    return n


def assemble(skin):
    body = parrot.build(skin)
    wings, w, controls = wing(skin)
    tails, t = tail(skin)
    n = skeleton(parrot.PIVOTS, w, t)
    shapes = {k.replace(".", "_"): v for k, v in body.items()}
    shapes.update(wings)
    shapes.update(tails)

    def joint(name):
        if name.startswith(("eyes", "beak", "eye", "bill")):
            return "head"
        return next(k for k in n if name == k or name.startswith(k + "_"))

    # Each material is indexed separately. Keep the exact triangle ranges in
    # the asset so projection never has to guess by color or vertex proximity.
    batches = [[], [], []]
    cursor = [0, 0, 0]
    sections = {}
    for name, tri in shapes.items():
        a = np.asarray(tri, dtype=float).reshape(-1, 9)
        if not np.isfinite(a).all() or not np.allclose(
            np.linalg.norm(a[:, 3:6], axis=1), 1, atol=0.002
        ):
            raise ValueError(f"Invalid surface: {name}")
        p, q, r = tri[:, :, :3].transpose(1, 0, 2)
        if np.linalg.norm(np.cross(q - p, r - p), axis=1).min() < 2.0e-8:
            raise ValueError(f"Degenerate triangles: {name}")
        mat = (
            2
            if "eye" in name
            else 1
            if name.startswith(("beak", "bill", "jaw", "foot", "toes", "rear"))
            else 0
        )
        k = joint(name)
        sections[name] = {"material": mat, "first": cursor[mat], "triangles": len(tri), "joint": k}
        cursor[mat] += len(tri)
        batches[mat].append(bind(a, k, n))
    arrays = []
    for batch in batches:
        if not batch:
            continue
        a = np.concatenate(batch).astype("<f4")
        v, index = np.unique(a, axis=0, return_inverse=True)
        arrays.append((v, index.flatten()))
    return arrays, n, controls, sections


def bind(a, k, n):
    xyz = a[:, :3]
    x, y, z = xyz.T
    joints = np.zeros((len(x), 4), int)
    weight = np.zeros_like(joints, dtype=float)
    names = list(n)
    joints[:, 0] = names.index(k)
    weight[:, 0] = 1.0

    def blend(other, fraction):
        b = np.clip(fraction, 0.0, 1.0)
        b = b * b * (3 - 2 * b)
        joints[:, 1] = np.where(b > 0, names.index(other), 0)
        weight[:, 1] = b
        weight[:, 0] = 1.0 - b
        joints[b == 1, 0] = 0

    if k.startswith(("arm_", "elbow_", "wrist_")):
        p = (xyz * [1 if k.endswith("R") else -1, 1, 1] - H) @ TILT
        anchor = (n[k][1] * [1 if k.endswith("R") else -1, 1, 1] - H) @ TILT
        blend(n[k][0], 0.26 * (1 - (p[:, 0] - anchor[0]) / 18.0))
    elif k == "neck":
        blend("body", (n["neck"][1][1] + 8 - y) / 35.0)
    elif k == "leg_L" or k == "leg_R":
        blend("body", (y - n[k][1][1] + 8) / 26.0)
    elif k == "body":
        blend("neck", (y - n["neck"][1][1] + 9) / 60.0)
    # Quills each use their own joint, keeping shafts stiff during the fold.
    pigment = np.rint(np.clip(a[:, 6:9], 0, 1) * 255) / 255.0
    linear = np.where(pigment > 0.04045, ((pigment + 0.055) / 1.055) ** 2.4, pigment / 12.92)
    uv = np.c_[x * 0.006 + z * 0.003, y * 0.0046 - z * 0.0017]
    if k.startswith(("quill", "arm", "elbow", "wrist")):
        uv = np.c_[z * 0.006 + y * 0.002, np.abs(x) * 0.005 - y * 0.003]
    assert np.allclose(weight.sum(1), 1.0) and np.isfinite(uv).all()
    return np.column_stack((xyz * 0.001, a[:, 3:6], linear, uv, joints, weight))


def plumage():
    rng = np.random.default_rng(1739)
    y, x = np.mgrid[:512, :512]
    v = gaussian_filter(rng.normal(size=x.shape), (13, 1.3), mode="wrap")
    v = (
        v / v.std() * 5
        + 2 * np.cos(0.39 * x + 0.47 * np.sin(0.037 * y))
        + rng.normal(size=x.shape) * 1.7
    )
    rgb = np.repeat(np.clip(246 + v, 215, 255).astype("u1")[:, :, None], 3, axis=2)
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, format="PNG")
    return f.getvalue()


def export(meshes, bones, actions, sections):
    g = GLB()
    doc = g.doc
    names = list(bones)
    nodes = []
    inv = []
    anims = []
    prims = []
    doc["extras"] = {"profile": "flockn.parrot.v1", "sections": sections}
    for i, (name, (parent, pos)) in enumerate(bones.items()):
        offset = pos - (bones[parent][1] if parent else 0)
        nodes.append({"name": name, "translation": (offset * 0.001).tolist()})
        if parent:
            nodes[names.index(parent)].setdefault("children", []).append(i)
        b = np.eye(4)
        b[3, :3] = -pos * 0.001
        inv.append(b)
    nodes.append({"mesh": 0, "skin": 0, "name": "Amazon"})
    doc.update(
        nodes=nodes,
        scenes=[{"nodes": [0, len(names)]}],
        animations=anims,
        skins=[
            {
                "name": "Aviary",
                "skeleton": 0,
                "joints": list(range(len(names))),
                "inverseBindMatrices": g.add(inv, "MAT4"),
            }
        ],
        images=[{"bufferView": g.view(plumage()), "mimeType": "image/png"}],
        textures=[{"source": 0}],
        materials=[],
        meshes=[{"name": "Amazon", "primitives": prims}],
    )
    for mat, (v, idx) in enumerate(meshes):
        m = {"roughnessFactor": [0.79, 0.48, 0.16][mat], "metallicFactor": 0.0}
        if mat == 0:
            m["baseColorTexture"] = {"index": 0}
        doc["materials"].append({"name": ["Vanes", "Horn", "Iris"][mat], "pbrMetallicRoughness": m})
        a = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(v[:, 6:9], kind=34962),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat == 0:
            a["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
        prims.append(
            {
                "attributes": a,
                "material": mat,
                "indices": g.add(idx, "SCALAR", "<u2" if len(v) < 65535 else "<u4", 34963),
            }
        )
    for action, (rot, tr) in actions.items():
        samplers = []
        channels = []
        times = g.add(np.arange(len(rot)) / FPS, "SCALAR", limits=True)
        for j, name in enumerate(names):
            for path, values, typ in [
                ("rotation", rot[:, j], "VEC4"),
                ("translation", tr[:, j], "VEC3"),
            ]:
                if path == "translation" and name not in ["body", "leg_L", "leg_R"]:
                    continue
                if name == "root":
                    continue
                channels.append({"sampler": len(samplers), "target": {"node": j, "path": path}})
                samplers.append(
                    {"input": times, "output": g.add(values, typ), "interpolation": "LINEAR"}
                )
        anims.append({"name": action, "samplers": samplers, "channels": channels})
    if not anims:
        del doc["animations"]
    return g.finish()


def build_master(color):
    """Return a self-contained animated parrot GLB, including source sections."""
    meshes, bones, controls, sections = assemble(color)
    return export(meshes, bones, bake(bones, controls), sections)
