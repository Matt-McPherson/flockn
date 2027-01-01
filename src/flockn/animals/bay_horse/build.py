"""Assemble reproducible FlockN / BlockN equine meshes, materials, skin and action curves."""

import argparse
import hashlib
import json
from pathlib import Path

import contract
import groom
import motion
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from flockn.anatomy import smooth, unit
from flockn.binary import GLB
from flockn.gltf_io import linear
from flockn.retopo import png

sha = lambda b: hashlib.sha256(b).hexdigest()
MATS = {
    "coat": ("Burnished bay", 0.555),
    "velvet": ("Soft muzzle", 0.64),
    "eye": ("Cornea", 0.083),
    "hoof": ("Hoof wall", 0.51),
    "dark": ("Shadow", 0.78),
    "hair": ("Jet mane and tail", 0.59),
    "globe": ("Pigmented sclera", 0.31),
}
MATS["meniscus"] = ("Tear film", 0.225)
MATS["face"] = ("Bay face and nasal velvet", 0.66)
PLAIN = ("eye", "dark", "globe", "meniscus")


def grain(kind):
    rng = np.random.default_rng(contract.SEED + list(MATS).index(kind))
    n = 512 if kind in ("coat", "hair") else 256
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))

    def noise(h, w, warp=None):
        v = gaussian_filter(rng.normal(size=(n, n)), (h, w), mode="wrap")
        v /= v.std()
        if warp is not None:
            v = map_coordinates(v, [y, x + warp], order=1, mode="grid-wrap")
        return v

    warp = 4 * noise(n / 14, n / 8) + 1.3 * noise(17, 19)
    fine = noise(0.34, 0.36)
    if kind == "coat":
        hair = noise(5.2, 0.60, warp)
        fibre = noise(2.9, 0.47, warp)
        v = (
            0.38 * hair
            + 0.39 * fibre
            + 0.13 * fine
            + 0.21 * noise(13.5, 2.7, warp)
            + 0.07 * noise(28, 26)
        )
        bright = 221 + 24 * v + 6 * np.maximum(fibre, 0.0) ** 2
    elif kind == "velvet":
        v = 0.52 * fine + 0.48 * noise(2.1, 1.5)
        bright = 237 + 14 * v
    elif kind == "hair":
        v = 0.39 * noise(52, 0.75) + 0.31 * noise(122, 2) + 0.18 * noise(42, 7) + 0.22 * fine
        bright = 197 + 76 * v
    elif kind == "hoof":
        v = 0.38 * noise(27, 0.58) + 0.24 * noise(7, 1.1) + 0.11 * fine + 0.33 * noise(0.8, 33)
        bright = 228 + 25 * v
    else:
        raise ValueError(kind)
    cc = np.stack([bright] * 3, axis=-1)
    h = gaussian_filter(v, 0.40, mode="wrap")
    dx = np.roll(h, 1, 1) - np.roll(h, -1, 1)
    dy = np.roll(h, 1, 0) - np.roll(h, -1, 0)
    normal = unit(np.dstack((dx, dy, np.full_like(dx, 4.5))))
    return png(Image.fromarray(np.rint(np.clip(cc, 0, 255)).astype("u1"))), png(
        Image.fromarray(np.rint(127.5 + 127.5 * normal).astype("u1"))
    )


def face_maps():
    """Longitudinal atlas in the skull frame: clipped coat → velvet → bare skin.

    Guard bands at the poles keep the nostril floors off the long-fibre tile.
    No face paint: the blaze, tonal variation and cavity pigment live on the mesh.
    """
    rng = np.random.default_rng(contract.SEED + 229)
    y, x = np.mgrid[:2048, :512].astype("f")

    def noise(h, w, warp=None):
        z = gaussian_filter(rng.standard_normal(x.shape, dtype="f"), (h, w), mode="wrap")
        if warp is not None:
            z = map_coordinates(z, [y, x + warp], order=1, mode="grid-wrap")
        return z / z.std()

    warp = 4 * noise(47, 13) + 1.2 * noise(15, 4) + 0.39 * noise(6, 2)
    fibre = noise(4.8, 0.63, warp)
    short = noise(2.35, 0.48, warp)
    speck = noise(0.34, 0.36)
    pile = noise(1.3, 0.84)
    grain = noise(2.7, 2.3)
    pores = np.clip((noise(0.66, 0.7) - 1.64) * 1.18, 0, 2.3)
    velvet = smooth(106, 124, (y * 0.36 - 52) / 3.82 + 0.8 * noise(22, 14) + 0.18 * grain)
    coat = (
        0.38 * fibre
        + 0.39 * short
        + 0.13 * speck
        + 0.21 * noise(13.5, 2.7, warp)
        + 0.07 * noise(28, 26)
    )
    leather = 0.48 * speck + 0.33 * pile + 0.17 * grain + 0.08 * noise(11, 11) - 0.37 * pores
    light = (1 - velvet) * (222 + 23 * coat + 6 * np.maximum(short, 0.0) ** 2) + velvet * (
        225 + 19 * leather + 6 * np.maximum(pile, 0.0) ** 2
    )
    height = gaussian_filter((1 - velvet) * coat + velvet * leather, 0.42, mode="wrap")
    dx = np.roll(height, 1, 1) - np.roll(height, -1, 1)
    dy = np.roll(height, 1, 0) - np.roll(height, -1, 0)
    normal = unit(np.dstack((dx, dy, np.full_like(dx, 4.1))))
    albedo = np.repeat(np.rint(np.clip(light, 0, 255)).astype("u1")[:, :, None], 3, axis=2)
    return png(Image.fromarray(albedo)), png(
        Image.fromarray(np.rint(127.5 + 127.5 * normal).astype("u1"))
    )


def load_parts(face, game):
    for name, mat, tri in face.parts(game=game):
        if name == "head" or name.startswith(("lid", "lower", "whisker")):
            # The bay coat comes down over the upper ridge, thinning towards
            # the dark skin of the mobile lid. Apply the same colour field on
            # each side of the stationary seam; no change to the rest of the coat.
            q = tri[:, :, :3].copy()
            q[:, :, 0] = abs(q[:, :, 0])
            q -= face.portrait.EYE
            x, y, z = [q @ axis for axis in (face.portrait.H, face.portrait.V, face.portrait.N)]
            if name.startswith("whisker"):
                tri[:, :, 6:9] *= (1.0 - 0.31 * smooth(0, 13, y))[:, :, None]
            else:
                d = y - 0.14 * x + 0.012 * x * x
                brow = (
                    smooth(10, 19, d)
                    * smooth(30, 19, d)
                    * smooth(32, 15, abs(x))
                    * smooth(0, 15, z)
                )
                c = tri[:, :, 6:9]
                c += brow[:, :, None] * 0.68 * (np.array([0.305, 0.173, 0.122]) - c)
                c *= (1.0 - 0.11 * brow)[:, :, None]
        if name.startswith("lower"):
            # Divide existing topology, not an overlay. Front two narrow
            # rings and their short return into the eye take a wet finish.
            ring = 2 * (22 if game else 42)
            assert len(tri) % ring == 0
            yield "lowerFilm" + name[-1], "meniscus", tri[: 3 * ring], None, None
            tri = tri[3 * ring :]
        yield name, ("face" if name == "head" else mat), tri, None, None
    for name, group, tri, uv in groom.sections(game):
        yield name, "hair", tri, uv, group


def facial_chunks(p, n, c, j, w, f, fn, port):
    # Local planar charts share a hair direction. Both sides of chart seams
    # use the very same positions, normal field, pigments and skin weights.
    q = p - port.P
    long = q @ port.T
    depth = q @ port.D
    basis = np.array([port.X, port.D, port.T])
    directions = fn @ basis.T
    ix = np.argmax(abs(directions), axis=1)
    # Only the nostril walls and ends require a cross-grain chart. Avoid
    # painting patterns across the upper eyelid or the brow fold.
    axis = p.copy()
    axis[:, 0] = abs(axis[:, 0])
    axis -= port.EYE
    center = axis[f].mean(1)
    r = np.hypot(center @ port.H / 52, (center @ port.V - 4) / 50)
    orbital = (r < 1) & (center @ port.N > -17)
    ix[orbital] = 0
    code = ix + 3 * (directions[np.arange(len(f)), ix] < 0)
    # Split transverse islands by face, never by vertex: a pole triangle
    # straddling a threshold must still use one affine projection.
    code[(ix == 2) & (long[f].mean(1) > 440)] += 6
    for k in np.unique(code):
        faces = f[code == k]
        if not len(faces):
            continue
        ids, inv = np.unique(faces, return_inverse=True)
        normal = n[ids]
        a = k % 3
        u, v = [(port.D, port.T), (port.X, port.T), (port.X, port.D)][a]
        x = q[ids] @ u
        y = long[ids] + 52
        if a == 2:
            # Turn the nap under the nose. Reserve the final 200 mm of
            # the map for these transverse cuts; no long fibres in the well.
            y = (665 + 0.65 * depth[ids]) if k >= 6 else (315 + 0.83 * depth[ids])
        assert y.min() > 0 and y.max() < 2048 * 0.36
        uv = np.c_[x / (512 * 0.36), y / (2048 * 0.36)]
        tan = unit(u - normal * (normal @ u)[:, None])
        sign = np.full(len(ids), np.sign(np.cross(u, v) @ basis[a]) * (1 if k % 6 < 3 else -1))
        yield (
            "face",
            "head",
            np.c_[p[ids] * 0.001, normal, c[ids], uv, j[ids], w[ids], tan, sign],
            inv.reshape(-1, 3),
        )


def assemble(face, rig, game, plan=None):
    """Rebuild the equine sections and their BlockN placement record without an editor."""
    sections = {}
    blocks = []
    metadata = {
        "name": "BayHorse",
        "game": game,
        "seed": contract.SEED,
        "unit_m": 0.001,
        "rig": {k: [a, np.asarray(b).tolist()] for k, (a, b) in rig.items()},
    }
    for i, (name, mat, tri, uv, group) in enumerate(load_parts(face, game)):
        assert name not in sections and mat in MATS and len(tri) > 0, (name, mat)
        t = tri.reshape(-1, 9)
        assert np.isfinite(t).all() and np.allclose(
            np.linalg.norm(t[:, 3:6], axis=-1), 1, atol=2e-4
        ), name
        rows, stream = np.unique(
            t if uv is None else np.c_[t, uv.reshape(-1, 2)], axis=0, return_inverse=True
        )
        p = rows[:, :3]
        n = rows[:, 3:6]
        col = rows[:, 6:9]
        indices = stream.reshape(-1, 3)
        pivot = (p.min(0) + p.max(0)) * 0.5
        meta = {
            "part": name,
            "material": mat,
            "triangles": len(indices),
            "sha256": sha(rows.round(7).astype("<f8").tobytes() + indices.astype("<i4").tobytes()),
        }
        if plan:
            record = plan["blocks"][i]
            assert record["parameters"] == meta, name
            p = p + (np.array(record["position"]) - pivot)
        m = trimesh.Trimesh(p, indices, vertex_normals=n, process=False)
        assert m.area_faces.min() > 1e-10, (name, m.area_faces.min())
        blocks.append(
            dict(
                block_id=i,
                position=pivot.tolist(),
                color=[200, 200, 200, 255],
                block_type="EQUINE_SECTION",
                dimensions=m.extents.tolist(),
                parameters=meta,
            )
        )
        m.visual.vertex_colors = np.rint(255 * np.clip(col, 0, 1)).astype("u1")
        sections[name] = (mat, m, rows[:, 9:] if uv is not None else None, group)
    return dict(
        schema_version="blockn.scene/v2",
        blocks=blocks,
        next_block_id=len(blocks),
        metadata=metadata,
    ), sections


def pack_weights(rig, weights, count, tag):
    keys = list(rig)
    w = np.zeros((count, len(keys)))
    for k, a in weights.items():
        w[:, keys.index(k)] = a
    assert np.isfinite(w).all() and w.min() > -1e-5 and w.sum(1).min() > 0.001, (
        tag,
        w.min(),
        w.sum(1).min(),
    )
    j = np.argsort(-w, axis=1, kind="stable")[:, :4]
    w = np.maximum(0.0, np.take_along_axis(w, j, axis=1))
    w[w < 1e-7] = 0
    w /= w.sum(1, keepdims=True)
    j[w == 0] = 0
    return j, w


def chunks(sections, rig, face):
    for tag, (mat, m, uv, g) in sections.items():
        p = m.vertices.view(np.ndarray)
        n = unit(m.vertex_normals.view(np.ndarray))
        c = linear(m.visual.vertex_colors[:, :3])
        f = m.faces.view(np.ndarray)
        w = groom.weights(g, p, uv[:, 1], face) if g else face.weights(tag, p)
        j, w = pack_weights(rig, w, len(p), tag)
        if mat == "hair":
            yield mat, tag, np.c_[p * 0.001, n, c, uv, j, w, np.zeros((len(p), 4))], f
            continue
        if mat in PLAIN:
            yield (
                mat,
                tag,
                np.c_[p * 0.001, n, c, np.zeros((len(p), 2)), j, w, np.zeros((len(p), 4))],
                f,
            )
            continue
        if tag == "head":
            yield from facial_chunks(p, n, c, j, w, f, m.face_normals, face.portrait)
            continue
        # Use orthogonal projected charts so the fine nap follows each anatomical region.
        a = np.argmax(abs(m.face_normals), axis=1)
        chart = a + 3 * (m.face_normals[np.arange(len(a)), a] < 0)
        size = {"coat": 208.0, "velvet": 89.0, "hoof": 146.0}[mat]
        for k in range(6):
            which = f[chart == k]
            if not len(which):
                continue
            idx, inv = np.unique(which, return_inverse=True)
            normal = n[idx]
            ix = k % 3
            axis = (ix + 1) % 3
            second = (ix + 2) % 3
            if ix == 0:
                axis, second = 2, 1
            if ix == 2:
                axis, second = 0, 1
            # Slight diagonal to comb the barrel's coat back along the ribcage.
            theta = 0.86 if ix == 0 and mat == "coat" and tag == "body" else 0.08
            U, V = np.eye(3)[[axis, second]]
            v = V * np.cos(theta) + U * np.sin(theta)
            u = U * np.cos(theta) - V * np.sin(theta)
            coords = np.c_[p[idx] @ u, p[idx] @ v] / size
            tangent = unit(u - normal * (normal @ u)[:, None])
            sign = np.full(len(idx), np.cross(u, v)[ix] * (1 if k < 3 else -1))
            yield (
                mat,
                tag,
                np.c_[p[idx] * 0.001, normal, c[idx], coords, j[idx], w[idx], tangent, sign],
                inv.reshape(-1, 3),
            )


def group(chunks):
    by = {k: [] for k in MATS}
    details = {}
    for mat, name, rows, indices in chunks:
        by[mat].append((name, rows, indices))
    result = []
    for mat, bits in by.items():
        if not bits:
            continue
        indices = []
        n = 0
        count = 0
        for name, v, f in bits:
            d = details.setdefault(name, dict(material=mat, first=count, faces=0, vertices=0))
            d["faces"] += len(f)
            d["vertices"] += len(v)
            indices.append(f + n)
            n += len(v)
            count += len(f)
        result.append((mat, np.vstack([v for _, v, _ in bits]), np.vstack(indices).ravel()))
    return result, details


def export(label, meshes, rig, actions):
    g = GLB()
    doc = g.doc
    doc["asset"]["generator"] = "FlockN / Bay Horse"
    doc["asset"]["extras"] = {
        "motion": "in place; actor travels along -Z",
        "metresPerSecond": {k: motion.speed(k) for k in actions},
    }
    bones = list(rig)
    nodes = []
    inv = []
    prims = []
    mats = []
    clips = []
    images = []
    tex = []
    for i, (key, (parent, p)) in enumerate(rig.items()):
        offset = (p - (rig[parent][1] if parent else 0)) * 0.001
        nodes.append({"name": key, "translation": offset.tolist()})
        if parent:
            assert bones.index(parent) < i
            nodes[bones.index(parent)].setdefault("children", []).append(i)
        a = np.eye(4)
        a[3, :3] = -p * 0.001
        inv.append(a)
    nodes.append({"mesh": 0, "skin": 0, "name": label})
    doc.update(
        nodes=nodes,
        scenes=[{"nodes": [0, len(rig)]}],
        skins=[
            {
                "name": "BayRig",
                "skeleton": 0,
                "joints": list(range(len(rig))),
                "inverseBindMatrices": g.add(inv, "MAT4"),
            }
        ],
        meshes=[{"name": label, "primitives": prims}],
        materials=mats,
        animations=clips,
        images=images,
        textures=tex,
    )

    def add(b, name):
        i = len(tex)
        images.append({"name": name, "bufferView": g.view(b), "mimeType": "image/png"})
        tex.append({"source": i})
        return i

    for i, (mat, v, idx) in enumerate(meshes):
        title, rough = MATS[mat]
        pbr = {"metallicFactor": 0.0, "roughnessFactor": rough}
        spec = {"name": title, "pbrMetallicRoughness": pbr}
        color = v[:, 6:9]
        # Keep the cornea out of the lowest two bins on engines that store
        # vertex colour as linear 8-bit channels. Product is unchanged in glTF.
        if mat in ("eye", "globe"):
            scale = 0.01 if mat == "eye" else 0.05
            assert color.max() <= scale
            color = color / scale
            pbr["baseColorFactor"] = [scale, scale, scale, 1.0]
        attrs = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(color, kind=34962),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat not in PLAIN:
            albedo, normal = face_maps() if mat == "face" else grain(mat)
            pbr["baseColorTexture"] = {"index": add(albedo, title + " pigment")}
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
            if mat != "hair":
                attrs["TANGENT"] = g.add(v[:, 19:23], "VEC4", kind=34962)
                spec["normalTexture"] = {
                    "index": add(normal, title + " nap"),
                    "scale": {"coat": 0.47, "hoof": 0.44, "velvet": 0.37, "face": 0.42}[mat],
                }
        mats.append(spec)
        prims.append(
            {
                "attributes": attrs,
                "material": i,
                "indices": g.add(idx, "SCALAR", "<u2" if len(v) < 65535 else "<u4", 34963),
            }
        )
    for name, (r, t) in actions.items():
        samplers = []
        channels = []
        time = g.add(np.arange(len(r)) / motion.FPS, "SCALAR", limits=True)
        for i in range(1, len(rig)):
            for path, data, kind in [
                ("rotation", r[:, i], "VEC4"),
                ("translation", t[:, i], "VEC3"),
            ]:
                if path == "translation" and all(
                    np.allclose(nodes[i]["translation"], f[:, i], atol=1e-9)
                    for _, f in actions.values()
                ):
                    continue
                channels.append({"sampler": len(samplers), "target": {"node": i, "path": path}})
                samplers.append(
                    {"input": time, "output": g.add(data, kind), "interpolation": "LINEAR"}
                )
        clips.append(
            {
                "name": name,
                "samplers": samplers,
                "channels": channels,
                "extras": {"loop": True, "travelMps": motion.speed(name)},
            }
        )
    return g.finish()


def build(face, out):
    out.mkdir(parents=True, exist_ok=False)
    rig = contract.base()
    rig.update(face.facial())
    rig.update(groom.bones())
    actions = motion.animate(rig, face, groom)
    for game in [True, False]:
        name = "BayHorse" + ("Game" if game else "Master")
        plan, parts = assemble(face, rig, game)
        placement = out / (name + ".assembly.json")
        placement.write_text(json.dumps(plan, indent=2))
        del parts
        rebuilt, parts = assemble(face, rig, game, json.loads(placement.read_bytes()))
        assert rebuilt == plan
        meshes, sections = group(chunks(parts, rig, face))
        glb = export(name, meshes, rig, actions)
        stats = dict(
            sha256=sha(glb),
            bytes=len(glb),
            blocks=len(parts),
            bones=len(rig),
            vertices=sum(len(v) for m, v, f in meshes),
            triangles=sum(len(f) // 3 for m, v, f in meshes),
            clips=motion.FRAMES,
        )
        print(name, stats, flush=True)
        stats.update(sections=sections)
        (out / (name + ".json")).write_text(json.dumps(stats, indent=2))
        (out / (name + ".glb")).write_bytes(glb)
    (out / "clips.json").write_text(
        json.dumps(
            dict(
                fps=motion.FPS,
                lengths=motion.FRAMES,
                speed={k: motion.speed(k) for k in actions},
                rig=len(rig),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    from model import equine

    parser = argparse.ArgumentParser(
        description="Build both bay warmblood models. Based on BlockN by Jordan Newman."
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="New directory for GLBs and assembly data"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    build(equine, args.output)
