"""Assemble and animate a pair of independently tessellated animal surfaces."""

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from flockn.anatomy import unit
from flockn.binary import GLB
from flockn.gltf_io import digest, linear
from flockn.retopo import png


def output_dir():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, required=True)
    return parser.parse_args().o


def knuckle_walker(name, scale, rig, parts, motion, coat, pigment):
    return Profile(
        name,
        rig,
        parts,
        (motion,),
        dict(
            skin=0.56,
            fur=0.79,
            hair=0.69,
            nail=0.39,
            eye=0.13,
            metal=0.26,
            pattern=0.74,
            matte=0.64,
            glint=0.18,
        ),
        {"glint": [0.7, 0.79, 0.9]},
        {"skin": 175.0, "fur": 245.0},
        pigment.maps,
        coat=coat,
        scale=scale,
        relief=0.59,
        travel="Stride",
    )


@dataclass
class Profile:
    name: str
    skeleton: object
    surfaces: tuple
    motions: tuple
    roughness: dict
    emission: dict
    projection: dict
    maps: object
    scale: float = 0.001
    relief: float = 0.42
    coat: object = None
    pattern: object = None
    iris: object = None
    travel: str = ""
    extra_rigs: tuple = ()
    skin_name: str = ""
    tint: float = 1.55
    animate_root: bool = True

    def build(self, out):
        out.mkdir(parents=True)
        rig = {}
        for module in (self.skeleton, *self.extra_rigs):
            extra = module.bones()
            assert not rig.keys() & extra.keys()
            rig.update(extra)
        rig = {k: (a, np.asarray(p, float)) for k, (a, p) in rig.items()}
        assert 0 < len(rig) < 256
        clips = actions(self, rig)
        speed = {self.travel: self.motions[0].SPEED * self.scale} if self.travel else {}
        source = None
        for game in (False, True):
            label = self.name + ("Game" if game else "Master")
            plan = assembly(self, game, rig)[0]
            path = out / (label + ".assembly.json")
            path.write_text(json.dumps(plan, indent=2))
            rebuilt, sections = assembly(self, game, rig, json.loads(path.read_bytes()))
            assert rebuilt == plan
            meshes, parts = combine(self, sections, rig)
            del sections
            glb = export(self, label, meshes, parts, rig, clips, source, speed)
            source = digest(glb)
            stats = dict(
                sha256=source,
                bytes=len(glb),
                blocks=len(parts),
                bones=len(rig),
                triangles=sum(len(f) for v, f in meshes.values()),
                clips=self.skeleton.FRAMES,
            )
            (out / (label + ".json")).write_text(json.dumps(stats, indent=2))
            (out / (label + ".glb")).write_bytes(glb)
            del meshes, glb
        (out / "clips.json").write_text(
            json.dumps(
                dict(
                    fps=self.skeleton.FPS, lengths=self.skeleton.FRAMES, rig=len(rig), speed=speed
                ),
                indent=2,
            )
        )


def assembly(profile, game, rig, replay=None):
    blocks = []
    sections = {}
    metadata = dict(
        seed=profile.skeleton.SEED,
        metresPerUnit=profile.scale,
        game=game,
        rig={k: [a, b.tolist()] for k, (a, b) in rig.items()},
    )
    for artist in profile.surfaces:
        rows = profile.coat.dress(artist, game) if profile.coat else artist.parts(game=game)
        for name, mat, tri, *maps in rows:
            assert name not in sections and mat in profile.roughness
            data = tri.reshape(-1, 9)
            if maps:
                data = np.c_[data, maps[0].reshape(-1, 2)]
            v, inv = np.unique(data, axis=0, return_inverse=True)
            f = inv.reshape(-1, 3)
            assert np.isfinite(v).all() and np.allclose(
                np.linalg.norm(v[:, 3:6], axis=1), 1, atol=0.0001
            ), name
            p = v[:, :3]
            origin = (p.min(0) + p.max(0)) / 2
            props = dict(
                name=name,
                mat=mat,
                triangles=len(f),
                digest=digest(v.round(7).astype("<f8").tobytes() + f.astype("<u4").tobytes()),
            )
            idx = len(blocks)
            if replay:
                rec = replay["blocks"][idx]
                assert rec["parameters"] == props, name
                p = p + (np.array(rec["position"]) - origin)
            mesh = trimesh.Trimesh(p, f, vertex_normals=v[:, 3:6], process=False)
            assert mesh.area_faces.min() > 1e-10, (name, mesh.area_faces.min())
            blocks.append(dict(position=origin.tolist(), parameters=props))
            mesh.visual.vertex_colors = np.rint(255 * np.clip(v[:, 6:9], 0, 1)).astype("u1")
            sections[name] = (artist, v[:, 9:] if maps else None, mesh, mat)
    return dict(metadata=metadata, blocks=blocks), sections


def combine(profile, sections, rig):
    bymat = {}
    parts = {}
    keys = list(rig)
    for name, (artist, uv, m, mat) in sections.items():
        p = np.asarray(m.vertices)
        f = np.asarray(m.faces)
        n = unit(np.asarray(m.vertex_normals))
        c = linear(m.visual.vertex_colors[:, :3])
        weights = (
            artist.weights(name, p, uv)
            if artist is profile.skeleton
            else artist.weights(name.removesuffix("_fibers"), p)
        )
        W = np.zeros((len(p), len(rig)))
        for bone, w in weights.items():
            W[:, keys.index(bone)] = w
        assert W.min() >= -1e-6 and np.allclose(W.sum(1), 1, atol=0.0001), name
        j = np.argsort(-W, axis=1, kind="stable")[:, :4]
        w = np.take_along_axis(W, j, axis=1)
        w[w < 1e-7] = 0
        j[w == 0] = 0
        w /= w.sum(1, keepdims=True)
        if mat in profile.projection:
            # Octant-split texture projection: keep texels near equal size on curled arms.
            axis = abs(m.face_normals).argmax(1)
            charts = axis + 3 * (m.face_normals[np.arange(len(f)), axis] < 0)
            groups = [
                (f[charts == a], p[:, [(a + 1) % 3, (a + 2) % 3]] / profile.projection[mat])
                for a in np.unique(charts)
            ]
        else:
            groups = [(f, uv if uv is not None else np.zeros((len(p), 2)))]
        group = bymat.setdefault(mat, [])
        start = sum(len(b) for a, b in group)
        parts[name] = dict(material=mat, first=start, triangles=len(f))
        for fs, coords in groups:
            sel, fi = np.unique(fs, return_inverse=True)
            group.append(
                (
                    np.c_[p[sel] * profile.scale, n[sel], c[sel], coords[sel], j[sel], w[sel]],
                    fi.reshape(-1, 3),
                )
            )
    meshes = {}
    for mat, group in bymat.items():
        offsets = np.cumsum([0] + [len(v) for v, _ in group])
        f = np.vstack([i + o for o, (_, i) in zip(offsets, group)])
        meshes[mat] = (np.vstack([v for v, i in group]), f)
    return meshes, parts


def tangent(v, f):
    p = v[f, :3]
    uv = v[f, 9:11]
    e = p[:, 1:] - p[:, :1]
    d = uv[:, 1:] - uv[:, :1]
    det = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
    assert np.min(abs(det)) > 1e-20
    a = (e[:, 0] * d[:, 1, 1, None] - e[:, 1] * d[:, 0, 1, None]) / det[:, None]
    T = np.zeros((len(v), 3))
    np.add.at(T, f, unit(a)[:, None, :])
    N = v[:, 3:6]
    T = unit(T - N * (T * N).sum(1)[:, None])
    S = np.zeros(len(v))
    np.add.at(S, f, np.sign(det)[:, None])
    return np.c_[T, np.where(S < 0, -1, 1)]


def actions(profile, rig):
    table = {}
    keys = list(rig)
    for clip, count in profile.skeleton.FRAMES.items():
        angles = np.zeros((count + 1, len(rig), 3))
        pos = np.tile(
            [p - rig[parent][1] if parent else p for parent, p in rig.values()], (count + 1, 1, 1)
        )
        for i in range(count + 1):
            for mod in profile.motions:
                rot, delta = mod.pose(clip, i / count)
                for k, r in rot.items():
                    angles[i, keys.index(k)] = r
                for k, d in delta.items():
                    pos[i, keys.index(k)] += d
        q = (
            Rotation.from_euler("xyz", angles.reshape(-1, 3), degrees=True)
            .as_quat()
            .reshape(count + 1, len(rig), 4)
        )
        for x in (pos, q):
            assert np.allclose(x[0], x[-1], atol=1e-6)
            x[-1] = x[0]
        table[clip] = (q, pos * profile.scale)
    return table


def export(profile, label, meshes, parts, rig, clips, source, speed):
    g = GLB()
    doc = g.doc
    doc["asset"]["generator"] = "FlockN / " + profile.name
    doc["asset"]["extras"] = {
        "seed": profile.skeleton.SEED,
        "forward": "-Z",
        "unit": "metre",
        "motion": "in place",
    }
    if speed:
        doc["asset"]["extras"][profile.travel.lower() + "MetresPerSecond"] = speed[profile.travel]
    if source:
        doc["asset"]["extras"]["sourceSha256"] = source
    bones = list(rig)
    nodes = []
    inv = []
    prims = []
    mats = []
    anim = []
    images = []
    tex = []
    for i, (k, (parent, p)) in enumerate(rig.items()):
        offset = (p - (rig[parent][1] if parent else 0)) * profile.scale
        nodes.append({"name": k, "translation": offset.tolist()})
        if parent:
            assert bones.index(parent) < i
            nodes[bones.index(parent)].setdefault("children", []).append(i)
        a = np.eye(4)
        a[3, :3] = -p * profile.scale
        inv.append(a)
    nodes.append({"mesh": 0, "skin": 0, "name": label})
    doc.update(
        nodes=nodes,
        scenes=[{"nodes": [0, len(rig)]}],
        skins=[
            {
                "name": profile.skin_name or profile.name + "Skin",
                "skeleton": 0,
                "joints": list(range(len(rig))),
                "inverseBindMatrices": g.add(inv, "MAT4"),
            }
        ],
        meshes=[{"name": label, "primitives": prims}],
        materials=mats,
        animations=anim,
        images=images,
        textures=tex,
        extras=dict(profile="flockn." + profile.name.lower() + ".v1", sections=parts),
    )

    def add(b, name):
        if source:
            im = Image.open(io.BytesIO(b))
            sz = (1024, 512) if name.startswith("dorsal") else (im.width // 2, im.height // 2)
            im = im.resize(sz, Image.Resampling.LANCZOS)
            if name.endswith("grain"):
                N = unit(np.asarray(im) / 127.5 - 1)
                im = Image.fromarray(np.rint((N + 1) * 127.5).astype("u1"))
            b = png(im)
        i = len(tex)
        images.append({"name": name, "bufferView": g.view(b), "mimeType": "image/png"})
        tex.append({"source": i})
        return i

    for i, (mat, (v, f)) in enumerate(meshes.items()):
        pbr = {
            "metallicFactor": 0.58 if mat == "metal" else 0.0,
            "roughnessFactor": profile.roughness[mat],
        }
        spec = {"name": mat, "pbrMetallicRoughness": pbr}
        attrs = {
            "POSITION": g.add(v[:, :3], kind=34962, limits=True),
            "NORMAL": g.add(v[:, 3:6], kind=34962),
            "COLOR_0": g.add(
                np.minimum(1.0, v[:, 6:9] * profile.tint)
                if mat in profile.projection
                else v[:, 6:9],
                kind=34962,
            ),
            "JOINTS_0": g.add(v[:, 11:15], "VEC4", "u1", 34962),
            "WEIGHTS_0": g.add(v[:, 15:19], "VEC4", kind=34962),
        }
        if mat in ("veil", "rim", "hair"):
            spec["doubleSided"] = True
        if mat == "veil":
            spec["alphaMode"] = "BLEND"
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 0.76]
        if mat in profile.emission:
            spec["emissiveFactor"] = profile.emission[mat]
        if mat in ("dorsal", "skin", "veil", "fur"):
            albedo, normal = profile.maps(mat)
            pbr["baseColorTexture"] = {"index": add(albedo, mat + " pigment")}
            attrs["TANGENT"] = g.add(tangent(v, f), "VEC4", kind=34962)
            spec["normalTexture"] = {"index": add(normal, mat + " grain"), "scale": profile.relief}
        if mat == "eye" and profile.iris:
            pbr["baseColorTexture"] = {"index": add(png(profile.iris()), "Iris")}
        if mat == "pattern":
            pbr["baseColorTexture"] = {"index": add(png(profile.pattern()), "Copper chevrons")}
        if "baseColorTexture" in pbr:
            attrs["TEXCOORD_0"] = g.add(v[:, 9:11], "VEC2", kind=34962)
        mats.append(spec)
        prims.append(
            {
                "attributes": attrs,
                "material": i,
                "indices": g.add(f.ravel(), "SCALAR", "<u2" if len(v) < 65535 else "<u4", 34963),
            }
        )
    for name, (r, t) in clips.items():
        samplers = []
        channels = []
        time = g.add(np.arange(len(r)) / profile.skeleton.FPS, "SCALAR", limits=True)
        for i in range(0 if profile.animate_root else 1, len(rig)):
            for slot, (path, data, kind) in enumerate(
                [("rotation", r[:, i], "VEC4"), ("translation", t[:, i], "VEC3")]
            ):
                ref = nodes[i]["translation"] if slot else [0, 0, 0, 1]
                if all(np.allclose(ref, pair[slot][:, i], atol=1e-9) for pair in clips.values()):
                    continue
                channels.append({"sampler": len(samplers), "target": {"node": i, "path": path}})
                samplers.append(
                    {"input": time, "output": g.add(data, kind), "interpolation": "LINEAR"}
                )
        anim.append(
            {"name": name, "samplers": samplers, "channels": channels, "extras": {"loop": True}}
        )
    return g.finish()
