"""Build both Flint meshes, replay the assembly and embed all maps and motion."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import coat
import dermis
import dog
import extremities as ears
import flex
import head as face
import mantle as body
import motion
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from flockn.anatomy import smooth, unit
from flockn.binary import GLB
from flockn.gltf_io import linear

MATS = {
    "coat": ("Winter saddle", 0.86),
    "face": ("Silver mask", 0.84),
    "socks": ("Socks and ears", 0.86),
    "skin": ("Skin", 0.58),
    "nose": ("Nose leather", 0.4),
    "eye": ("Pale amber", 0.081),
    "dark": ("Shadow", 0.71),
    "film": ("Tear line", 0.19),
    "claw": ("Black horn", 0.48),
    "pad": ("Paw pad", 0.6),
    "tongue": ("Tongue", 0.48),
    "gum": ("Gums", 0.44),
    "tooth": ("Ivory", 0.39),
    "whisker": ("Whiskers", 0.62),
    "guards": ("Guard hairs", 0.83),
}
PLAIN = {"dark", "eye", "film", "claw", "gum", "tongue", "whisker", "tooth"}
MODULES = (body, face, ears)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assemble(rig, game, plan=None):
    blocks = []
    sections = {}
    authors = {}
    metadata = {
        "name": "Flint",
        "game": game,
        "seed": dog.SEED,
        "unit_m": 0.001,
        "rig": {k: [a, np.asarray(b).tolist()] for k, (a, b) in rig.items()},
    }
    for mod in MODULES:
        for name, mat, t in mod.parts(game):
            assert name not in authors and mat in MATS and len(t) and t.shape[1:] == (3, 9), name
            authors[name] = mod
            i = len(blocks)
            rows, idx = np.unique(t.reshape(-1, 9), axis=0, return_inverse=True)
            p, n, c = np.split(rows, 3, axis=1)
            f = idx.reshape(-1, 3)
            assert np.isfinite(rows).all() and np.allclose(
                np.linalg.norm(n, axis=1), 1, atol=1e-4
            ), name
            center = (p.min(0) + p.max(0)) * 0.5
            meta = dict(
                part=name,
                material=mat,
                artist=mod.__name__,
                faces=len(f),
                sha256=sha(rows.round(7).astype("<f8").tobytes() + f.astype("<i4").tobytes()),
            )
            if plan:
                rec = plan["blocks"][i]
                assert rec["parameters"] == meta, name
                p = p + (np.array(rec["position"]) - center)
            m = trimesh.Trimesh(p, f, vertex_normals=n, process=False)
            assert m.area_faces.min() > 1e-12, (name, m.area_faces.min())
            # Preserve the original 8-bit sRGB vertex colors across placement replay.
            tint = np.rint(255 * np.clip(c, 0, 1)).astype("u1")
            m.visual.vertex_colors = tint
            assert np.array_equal(m.visual.vertex_colors[:, :3], tint)
            blocks.append(
                dict(
                    block_id=i,
                    position=center.tolist(),
                    color=[200, 200, 200, 255],
                    block_type="CANINE_SECTION",
                    dimensions=m.extents.tolist(),
                    parameters=meta,
                )
            )
            sections[name] = (mat, m)
    record = dict(
        schema_version="blockn.scene/v2",
        blocks=blocks,
        next_block_id=len(blocks),
        metadata=metadata,
    )
    return record, sections, authors


def port_data(game, items):
    ports = [(dog.port(game), "neck")] + [
        (dog.port(game, rear, s), ("rearPaw" if rear else "frontPaw") + side)
        for rear in [False, True]
        for side, s in dog.SIDES
    ]
    for ring, key in ports:
        found = defaultdict(list)
        for tag, (m, mat, p, n, c, j, w) in items.items():
            if mat not in ("skin", "coat"):
                continue
            for i, indices in enumerate(cKDTree(p).query_ball_point(ring, 1.0e-5)):
                for ix in indices:
                    found[i].append((tag, ix))
        for i, q in enumerate(ring):
            pair = found[i]
            assert len(pair) >= 2 and len({x[0] for x in pair}) >= 2, (key, i, pair)
            norm = unit(sum(items[tag][3][ix] for tag, ix in pair))
            col = np.mean([items[tag][4][ix] for tag, ix in pair], axis=0)
            assert min(norm @ items[tag][3][ix] for tag, ix in pair) > 0.15, (key, i)
            for tag, ix in pair:
                m, mat, p, n, c, j, w = items[tag]
                p[ix] = q
                n[ix] = norm
                c[ix] = col
                if key == "neck":
                    w[ix] = [1, 0, 0, 0]
                    j[ix] = [list(dog.base()).index(key), 0, 0, 0]
                else:
                    assert j[ix, 0] == list(dog.base()).index(key) and w[ix, 0] > 0.9999, (
                        tag,
                        key,
                        j[ix],
                        w[ix],
                    )
                    w[ix] = [1, 0, 0, 0]
                    j[ix, 1:] = 0


def throat(items, rig):
    # Head lift is carried progressively across a tilted rather than a horizontal cut.
    for tag in ("body", "skull"):
        m, mat, p, n, c, j, w = items[tag]
        x, u, v = dog.uv(p)
        d = (u - 125) * 0.824 + (v - 105) * 0.567
        dorsal = smooth(138, 85, v)
        h = smooth(35 + 12 * dorsal, -29 - 10 * dorsal, d)
        t = smooth(85, 48, d) * smooth(-28, -18, d)
        if tag == "skull":
            t *= smooth(82, 91, u) + smooth(91, 82, u) * smooth(123, 135, v)
        chest = (1 - h) * smooth(89, 4, d)
        band = t > 0
        values = {}
        for i, key in enumerate(rig):
            values[key] = ((j == i) * w).sum(1)
        for key in rig:
            target = (
                h
                if key == "head"
                else chest
                if key == "neck"
                else (1 - h - chest)
                if key == "chest"
                else 0.0 * h
            )
            values[key][band] = ((1 - t) * values[key] + t * target)[band]
        j[:], w[:] = pack_weights(rig, values, len(p), tag)
    # The throat weld is triangular at low resolution; comb the normals over
    # both sides with area weights so the denser head patch does not dominate.
    pp = []
    nn = []
    aa = []
    regions = []
    for k in ("skull", "body"):
        m, _, p, n, c, j, w = items[k]
        x, u, v = dog.uv(p)
        d = (u - 125) * 0.824 + (v - 105) * 0.567
        ids = np.flatnonzero(abs(d) < 32)
        area = np.bincount(m.faces.ravel(), weights=np.repeat(m.area_faces, 3))
        pp.append(p[ids])
        nn.append(n[ids])
        aa.append(area[ids])
        regions.append((n, ids, d[ids]))
    points = np.vstack(pp)
    norms = np.vstack(nn)
    area = np.concatenate(aa)
    tree = cKDTree(points)
    mat = tree.sparse_distance_matrix(tree, 54.0, output_type="coo_matrix")
    mat.data[:] = np.exp(-0.5 * (mat.data / 20.0) ** 2) * area[mat.col]
    target = unit(mat @ norms)
    off = 0
    for n, ids, d in regions:
        blend = smooth(22, 3, abs(d))[:, None]
        n[ids] = unit(n[ids] * (1 - blend) + target[off : off + len(d)] * blend)
        off += len(d)


def head_fit(items):
    skull, _, p, n, c, _, _ = items["skull"]
    tree = cKDTree(p)
    for side, _ in dog.SIDES:
        # Share normals on the exact socket ring, not on the moving folds.
        if "orbit" + side in items:
            _, _, q, v, tint, _, _ = items["orbit" + side]
            gap, ii = tree.query(q)
            edge = gap < 1e-6
            ix = ii[edge]
            n[ix] = v[edge] = unit(n[ix] + v[edge])
            tint[edge] = c[ix]
        # The earpiece seats inside the skull. Sample the actual temple at
        # the insertion instead of the ellipsoid used to design the pinna.
        _, _, q, v, tint, j, w = items["ear" + side]
        ids = np.flatnonzero(tree.query(q)[0] < 19)
        if not len(ids):
            continue
        faces = skull.faces.view(np.ndarray)
        tri = p[faces]
        cand = cKDTree(tri.mean(1)).query(q[ids], k=24)[1]
        points = trimesh.triangles.closest_point(
            tri[cand].reshape(-1, 3, 3), np.repeat(q[ids], 24, axis=0)
        ).reshape(-1, 24, 3)
        d = np.linalg.norm(q[ids, None, :] - points, axis=2)
        k = d.argmin(1)
        r = np.arange(len(k))
        surf = faces[cand[r, k]]
        wts = trimesh.triangles.points_to_barycentric(p[surf], points[r, k])
        target = unit(np.einsum("ni,nij->nj", wts, n[surf]))
        shade = np.einsum("ni,nij->nj", wts, c[surf])
        a = smooth(16, 0.7, d[r, k])[:, None]
        b = a * 0.95 * smooth(-0.7, 0.3, (target * v[ids]).sum(1))[:, None]
        v[ids] = unit(v[ids] * (1 - b) + target * b)
        tint[ids] += a * (shade - tint[ids])


def charts(m, mat):
    a = np.argmax(abs(m.face_normals), axis=1)
    chart = a + 3 * (m.face_normals[np.arange(len(a)), a] < 0)
    for k in range(6):
        which = m.faces[chart == k]
        if not len(which):
            continue
        ids, inv = np.unique(which, return_inverse=True)
        ax = k % 3
        uv = (
            m.vertices.view(np.ndarray)[ids][:, [(ax + 1) % 3, (ax + 2) % 3]]
            / {"skin": 42.0, "nose": 34.0, "pad": 37.0}[mat]
        )
        yield ids, inv.reshape(-1, 3), (ax + 1) % 3, (1 if k < 3 else -1), uv


def chunks(sections, authors, rig, game, maps):
    items = {}
    for tag, (mat, m) in sections.items():
        mod = authors[tag]
        p = np.array(m.vertices)
        n = unit(np.array(m.vertex_normals))
        c = linear(m.visual.vertex_colors[:, :3])
        w = mod.weights(tag, p)
        if tag == "body":
            w = flex.balance(p, m.faces, w, rig, game)
        if mat == "eye":
            c *= np.array([0.67, 0.69, 0.69])
        j, w = pack_weights(rig, w, len(p), tag)
        items[tag] = (m, mat, p, n, c, j, w)
    port_data(game, items)
    throat(items, rig)
    head_fit(items)
    choices = {body: "coat", face: "face", ears: "socks"}
    islands = {}
    for mod, kind in choices.items():
        group = {k: item for k, item in items.items() if item[1] == "coat" and authors[k] is mod}
        if group:
            res = {"coat": (2048, 3072), "face": (1024, 2048), "socks": (1024, 1024)}[kind][
                not game
            ]
            patches, maps[kind] = coat.bake(group, res, ("game-" if game else "master-") + kind)
            islands.update(patches)
    for seed, (tag, (m, mat, p, n, c, j, w)) in enumerate(items.items()):
        if mat == "coat":
            hair = coat.cards(tag, items[tag], game, seed, len(rig))
            if hair is not None:
                yield hair
            mat = choices[authors[tag]]
        if mat in PLAIN:
            yield (
                mat,
                tag,
                np.c_[p * 0.001, n, c, np.zeros((len(p), 2)), j, w, np.zeros((len(p), 4))],
                m.faces.view(np.ndarray),
            )
            continue
        if tag in islands:
            geo = islands[tag]
            c = np.ones_like(c)
        else:
            geo = charts(m, mat)
            maps[mat] = dermis.grain(mat)
        for ix, f, axis, sign, uv in geo:
            u = np.eye(3)[axis]
            normal = n[ix]
            tan = unit(u - normal * normal[:, axis, None])
            bad = np.linalg.norm(tan, axis=1) < 0.99
            if bad.any():
                tan[bad] = unit(np.cross(normal[bad], np.eye(3)[(axis + 1) % 3]))
            yield (
                mat,
                tag,
                np.c_[p[ix] * 0.001, normal, c[ix], uv, j[ix], w[ix], tan, np.full(len(ix), sign)],
                f,
            )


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


def export(label, meshes, rig, actions, maps):
    g = GLB()
    doc = g.doc
    doc["asset"]["generator"] = "FlockN / Flint"
    doc["asset"]["extras"] = {
        "motion": "in place; actor travels along -Z",
        "metresPerSecond": {k: motion.speed(k) for k in actions},
    }
    doc["asset"]["extras"]["credit"] = (
        "Based on [BlockN](https://github.com/newjordan/BlockN) by [Jordan Newman](https://github.com/newjordan)"
    )
    doc["asset"]["extras"]["sourceLicense"] = (
        Path(__file__).resolve().parents[1] / "LICENSE"
    ).read_text(encoding="utf-8")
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
                "name": "FlintRig",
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
        if mat in ("eye", "nose"):
            assert np.ptp(color) > 0.01, mat
        # Keep the cornea out of the lowest two bins on engines that store
        # vertex colour as linear 8-bit channels. Product is unchanged in glTF.
        if mat == "nose":
            # Depth cue only in the nostril funnel. Use baked occlusion so
            # studio reflections are present on the ala but not its dark bed.
            from PIL import Image

            from flockn.retopo import png

            depth = smooth(0.0035, 0.014, color.mean(1))
            mask = np.tile(np.arange(256, dtype="u1"), (8, 1))
            ao = add(png(Image.fromarray(mask).convert("RGB")), "Nasal cavity occlusion")
            spec["occlusionTexture"] = {"index": ao, "texCoord": 1}
        if mat in ("eye", "dark", "nose"):
            scale = min(1.0, max(0.03, float(color.max())))
            color = color / scale
            pbr["baseColorFactor"] = [scale, scale, scale, 1.0]
        assert np.isfinite(v).all() and color.min() >= 0 and color.max() <= 1.00001, mat
        attrs = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(color, kind=34962),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat == "nose":
            attrs["TEXCOORD_1"] = g.add(
                np.c_[0.002 + 0.996 * depth, np.full(len(depth), 0.5)], "VEC2", kind=34962
            )
        if mat == "guards":
            pbr["baseColorTexture"] = {"index": add(coat.locks(), title)}
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
            spec.update(alphaMode="MASK", alphaCutoff=0.36, doubleSided=False)
        elif mat not in PLAIN:
            albedo, normal = maps[mat]
            pbr["baseColorTexture"] = {"index": add(albedo, title + " pigment")}
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
            attrs["TANGENT"] = g.add(v[:, 19:23], "VEC4", kind=34962)
            spec["normalTexture"] = {
                "index": add(normal, title + " relief"),
                "scale": {
                    "skin": 0.15,
                    "nose": 0.5,
                    "pad": 0.34,
                    "coat": 0.39,
                    "face": 0.26,
                    "socks": 0.32,
                }[mat],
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


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    rig = dog.base()
    rig.update(flex.bones())
    for mod in MODULES:
        extra = mod.bones()
        assert not extra.keys() & rig.keys()
        rig.update(extra)
    actions = motion.animate(rig, face, ears)
    print("Rig", len(rig), list(rig))
    for game in (True, False):
        name = "Flint" + ("Game" if game else "Master")
        plan = assemble(rig, game)[0]
        placement = out / (name + ".assembly.json")
        placement.write_text(json.dumps(plan, indent=2))
        rebuilt, parts, authors = assemble(rig, game, json.loads(placement.read_bytes()))
        assert rebuilt == plan
        maps = {}
        meshes, sections = group(chunks(parts, authors, rig, game, maps))
        glb = export(name, meshes, rig, actions, maps)
        stats = dict(
            sha256=sha(glb),
            bytes=len(glb),
            blocks=len(parts),
            bones=len(rig),
            vertices=sum(len(v) for m, v, f in meshes),
            triangles=sum(len(f) // 3 for m, v, f in meshes),
            clips=motion.FRAMES,
            materials=[m for m, _, _ in meshes],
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path, help="New output directory")
    build(parser.parse_args().output)
