"""Assemble the BlockN bind poses, pivoted at their actual joints, for Godot.

The four moving parts share feather/keratin materials instead of issuing a
draw per swatch. The linear per-vertex albedo preserves the sculpted markings.
"""

import numpy as np

from . import seabirds as birds
from . import solids
from .binary import pack_glb


def assemble(species):
    data = bytearray()
    doc = {
        "asset": {"version": "2.0", "generator": "FlockN"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "materials": [
            {"name": k, "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": r}}
            for k, r in [("Plumage", 0.81), ("Horn", 0.41), ("Eye", 0.115)]
        ],
    }

    def put(a, position=False):
        raw = a.tobytes()
        attrs = {
            "bufferView": len(doc["bufferViews"]),
            "componentType": 5126,
            "count": len(a),
            "type": "VEC3",
        }
        if position:
            attrs.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        doc["accessors"].append(attrs)
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(data), "byteLength": len(raw), "target": 34962}
        )
        data.extend(raw)
        return len(doc["accessors"]) - 1

    pivots = birds.PIVOTS[species]
    for joint, pivot in pivots.items():
        with solids.batch() as parts:
            birds.generate(species, joint)
            groups = {}
            for token, pieces in sorted(parts.items()):
                color, _, rough = birds.PAINT[token]
                rgb = np.array(list(bytes.fromhex(color))) / 255.0
                rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                group = 0 if rough > 0.6 else 1 if rough > 0.2 else 2
                tri = np.concatenate(pieces) - pivot
                groups.setdefault(group, []).append((tri, np.broadcast_to(rgb, tri.shape)))
        primitives = []
        for material, items in sorted(groups.items()):
            triangles, colors = (np.concatenate(seq).astype("<f4") for seq in zip(*items))
            a, b, c = triangles.astype("f8").transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            lengths = np.linalg.norm(normals, axis=1)
            assert lengths.min() > 1e-12 and np.isfinite(triangles).all()
            normals = (normals / lengths[:, None]).astype("<f4")
            attr = {
                "POSITION": put(triangles.reshape(-1, 3), True),
                "NORMAL": put(normals.repeat(3, axis=0)),
                "COLOR_0": put(colors.reshape(-1, 3)),
            }
            primitives.append({"attributes": attr, "material": material})
        node = {"name": joint, "mesh": len(doc["meshes"]), "translation": list(pivot)}
        if joint == "body":
            node.update(extras={"waterline": birds.WATER[species]})
        if joint == "head":
            node["translation"] = (np.array(pivot) - pivots["body"]).tolist()
            doc["nodes"][0]["children"] = [len(doc["nodes"])]
        else:
            doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(node)
        doc["meshes"].append({"name": species + "_" + joint, "primitives": primitives})
    doc["buffers"] = [{"byteLength": len(data)}]
    return pack_glb(doc, data)
