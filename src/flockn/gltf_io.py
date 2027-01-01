"""Small GLB adapter for FlockN's tightly packed glTF 2.0 meshes.

Geometry/ray distances in mm internally; all disk data in metres. Linear RGB
throughout, except for sRGB PNG files. Animation/bind bytes are copied exactly.
"""

import hashlib
import io
import json
import struct
import subprocess
from contextlib import ExitStack
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .binary import pack_glb

HERE = Path(__file__).resolve().parent
TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
CHANNELS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
digest = lambda b: hashlib.sha256(b).hexdigest()


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.rint(np.where(x > 0.0031308, 1.055 * x ** (1 / 2.4) - 0.055, x * 12.92) * 255).astype(
        "u1"
    )


def linear(c):
    x = c.astype("f") / 255
    return np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)


# Resolve each byte through the same float32 conversion as the sampler, without
# allocating several full-size floating point intermediates for every map.
_COLOR = linear(np.arange(256))
_NORMAL = np.arange(256, dtype="f") / 127.5 - 1.0
_TEXTURE_LIMIT = 512 << 20
_TEXTURE_LOCK = Lock()
_LIVE_MAPS = WeakValueDictionary()  # Count maps even if a part outlives its Model.


def mix(p, w):
    return np.einsum("ni,nik->nk", w, p)


def sample(tex, uv):
    if tex is None:
        return 1.0
    h, w = tex.shape[:2]
    p = uv * [w, h] - 0.5
    lo = np.floor(p).astype(int)
    x = lo[:, 0] % w
    y = lo[:, 1] % h
    xx = (x + 1) % w
    yy = (y + 1) % h
    u, v = (p - lo).T[:, :, None]
    return (tex[y, x] * (1 - u) + tex[y, xx] * u) * (1 - v) + (
        tex[yy, x] * (1 - u) + tex[yy, xx] * u
    ) * v


class Rays:
    def __enter__(self):
        self.proc = subprocess.Popen(
            ["node", HERE / "cast.cjs"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        return self

    def __exit__(self, *unused):
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self.proc.wait() and not unused[0]:
            raise RuntimeError("CPU ray worker failed")

    def cast(self, faces, origin, direction):
        count = len(origin)
        p = self.proc
        assert origin.shape == direction.shape == (count, 3) and faces.shape[1:] == (3, 3)
        p.stdin.write(struct.pack("<II", len(faces), count))
        p.stdin.write(np.asarray(faces, "<f4").tobytes())
        p.stdin.write(np.column_stack((origin, direction)).astype("<f4").tobytes())
        p.stdin.flush()
        ids, u, v, dist = np.frombuffer(p.stdout.read(count * 16), "<f4").reshape(-1, 4).T
        return ids.astype(int), np.column_stack((1.0 - u - v, u, v)), dist


class Model:
    """Read a FlockN GLB. Use load_textures=False for geometry and rig checks."""

    def __init__(self, path, *, load_textures=True):
        data = path if isinstance(path, bytes) else Path(path).read_bytes()
        self.sha = digest(data)
        magic, version, length, n, typ = struct.unpack_from("<4sIIII", data)
        assert (magic, version, length, typ) == (b"glTF", 2, len(data), 0x4E4F534A)
        self.doc = d = json.loads(data[20 : 20 + n])
        self.blob = data[28 + n :]
        assert len(d["meshes"]) == len(d["skins"]) == 1
        self.skin = d["skins"][0]
        self.bones = [d["nodes"][k]["name"] for k in self.skin["joints"]]
        self.ib = self.access(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        # Different material, texture and image IDs may point at the same bytes.
        images = d.get("images", []) if load_textures else []
        self._regions = [self._bounds(im["bufferView"]) for im in images]
        self._colors = {}
        self._normals = {}

        def region(ref):
            if ref is not None and load_textures:
                return self._regions[d["textures"][ref["index"]]["source"]]

        prims = d["meshes"][0]["primitives"]
        materials = [d["materials"][p["material"]] for p in prims]
        pbr = [mat["pbrMetallicRoughness"] for mat in materials]
        colors = [region(m.get("baseColorTexture")) for m in pbr]
        normals = [region(mat.get("normalTexture")) for mat in materials]
        self._read_maps(colors, normals)
        self.prims = []
        for p, m, color, normal in zip(prims, pbr, colors, normals):
            a = {k: self.access(i) for k, i in p["attributes"].items()}
            self.prims.append(
                {
                    "p": a["POSITION"].astype(float) * 1000,
                    "n": a["NORMAL"],
                    "c": a.get("COLOR_0", np.ones_like(a["POSITION"])),
                    "uv": a.get("TEXCOORD_0"),
                    "j": a["JOINTS_0"].astype(int),
                    "w": a["WEIGHTS_0"],
                    "f": self.access(p["indices"]).reshape(-1, 3).astype(int),
                    "t": a.get("TANGENT"),
                    "normal_tex": self._normals.get(normal),
                    "tex": self._colors.get(color),
                    "rough": m["roughnessFactor"],
                }
            )
        self.faces = sum(len(q["f"]) for q in self.prims)
        self.vertices = sum(len(q["p"]) for q in self.prims)

    def _read_maps(self, colors, normals=()):
        # Check the whole batch from headers before decoding any pixels. Serialize
        # admission and registration so concurrent readers cannot spend the same bytes.
        with _TEXTURE_LOCK, ExitStack() as stack:
            pending = {}
            for regions, cache, lut in (
                (colors, self._colors, _COLOR),
                (normals, self._normals, _NORMAL),
            ):
                for key in set(regions) - cache.keys() - {None}:
                    pending.setdefault(key, []).append((cache, lut))
            if not pending:
                return
            used = sum(a.nbytes for a in _LIVE_MAPS.values())
            opened = {}
            for key, roles in pending.items():
                start, end = key
                stream = io.BytesIO(self.blob[start:end])
                im = stack.enter_context(Image.open(stream, formats=("PNG", "JPEG")))
                used += im.width * im.height * 3 * _COLOR.itemsize * len(roles)
                if used > _TEXTURE_LIMIT:
                    raise MemoryError(
                        f"FlockN decoded textures exceed {_TEXTURE_LIMIT / 2**20:g} MiB. "
                        "Release unused models or use Model(..., load_textures=False)."
                    )
                opened[key] = im
            for key, im in opened.items():
                rgb = np.asarray(im.convert("RGB"))
                im.close()
                for cache, lut in pending[key]:
                    data = lut[rgb]
                    data.flags.writeable = False
                    cache[key] = data
                    _LIVE_MAPS[id(data)] = data

    @cached_property
    def images(self):
        """All embedded images in linear RGB, for tools that re-encode them."""
        self._read_maps(self._regions)
        return [self._colors[key] for key in self._regions]

    def _bounds(self, k):
        v = self.doc["bufferViews"][k]
        assert "byteStride" not in v
        a = v.get("byteOffset", 0)
        return a, a + v["byteLength"]

    def view(self, k):
        start, end = self._bounds(k)
        return self.blob[start:end]

    def access(self, k):
        a = self.doc["accessors"][k]
        assert "sparse" not in a and not a.get("normalized")
        return np.frombuffer(
            self.view(a["bufferView"]), TYPES[a["componentType"]], offset=a.get("byteOffset", 0)
        ).reshape(a["count"], CHANNELS[a["type"]])

    def clips(self):
        clips = {}
        nodes = self.doc["nodes"]
        nj = len(self.bones)
        assert self.skin["joints"] == list(range(nj))
        for a in self.doc.get("animations", []):
            ts = self.access(a["samplers"][0]["input"])
            mat = np.tile(np.eye(4), (len(ts), nj, 1, 1))
            mat[:, :, :3, 3] = [x["translation"] for x in nodes[:nj]]
            for c in a["channels"]:
                k = c["target"]["node"]
                s = a["samplers"][c["sampler"]]
                v = self.access(s["output"])
                assert np.array_equal(ts, self.access(s["input"]))
                if c["target"]["path"] == "translation":
                    mat[:, k, :3, 3] = v
                else:
                    mat[:, k, :3, :3] = Rotation.from_quat(v).as_matrix()
            for i, node in enumerate(nodes[:nj]):
                for k in node.get("children", []):
                    assert k > i
                    mat[:, k] = mat[:, i] @ mat[:, k]
            skin = mat @ self.ib
            skin[:, :, :3, 3] *= 1000
            clips[a["name"]] = skin
        return clips

    def rebuild(self, geometry, texture, normal):
        d = deepcopy(self.doc)
        buf = bytearray()
        views = d["bufferViews"] = []
        aa = d["accessors"] = []
        d.pop("extras", None)
        d["asset"]["generator"] = "FlockN / section retopology / 1"
        d["asset"]["extras"] = {"sourceSha256": self.sha}

        def view(b, kind=None):
            v = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(b)}
            views.append(v)
            if kind:
                v["target"] = kind
            buf.extend(b)
            buf.extend(b"\0" * (-len(buf) % 4))
            return len(views) - 1

        def add(arr, typ="VEC3", ct=5126, target=34962, bounds=False):
            a = np.asarray(arr, dtype=TYPES[ct])
            assert np.isfinite(a).all()
            item = {
                "bufferView": view(a.tobytes(), target),
                "componentType": ct,
                "count": len(a),
                "type": typ,
            }
            if bounds:
                item.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
            aa.append(item)
            return len(aa) - 1

        memo = {}

        def keep(i):
            if i not in memo:
                a = deepcopy(self.doc["accessors"][i])
                a["bufferView"] = view(self.view(a["bufferView"]))
                memo[i] = len(aa)
                aa.append(a)
            return memo[i]

        d["skins"][0]["inverseBindMatrices"] = keep(self.skin["inverseBindMatrices"])
        for clip in d["animations"]:
            for s in clip["samplers"]:
                for k in ["input", "output"]:
                    s[k] = keep(s[k])
        d["images"] = [
            {
                "bufferView": view(texture),
                "mimeType": "image/png",
                "name": "Plumage + horn + eye | base color",
            }
        ]
        d["images"].append(
            {
                "bufferView": view(normal),
                "mimeType": "image/png",
                "name": "Anatomical detail | tangent normal",
            }
        )
        d["textures"] = [{"source": 0}, {"source": 1}]
        prims = d["meshes"][0]["primitives"] = []
        for i, (p, n, uv, j, w, f, tang) in enumerate(geometry):
            assert len(p) < 65535 and max(f.flatten()) < len(p) and np.min(f) >= 0
            d["materials"][i]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
            d["materials"][i]["normalTexture"] = {"index": 1}
            attrs = {
                "POSITION": add(p * 0.001, bounds=True),
                "NORMAL": add(n),
                "TANGENT": add(tang, "VEC4"),
                "TEXCOORD_0": add(uv, "VEC2"),
                "JOINTS_0": add(j, "VEC4", 5121),
                "WEIGHTS_0": add(w, "VEC4"),
            }
            prims.append(
                {
                    "material": i,
                    "attributes": attrs,
                    "indices": add(f.ravel(), "SCALAR", 5123, 34963),
                }
            )
        return pack_glb(d, buf)


def deform(q, pose):
    mat = np.einsum("ij,ijkl->ikl", q["w"], pose[q["j"], :3, :])
    r = mat[:, :, :3]
    return (
        np.einsum("ijk,ik->ij", r, q["p"]) + mat[:, :, 3],
        unit(np.einsum("ijk,ik->ij", r, q["n"])),
    )


def frame(n, t):
    u = unit(t[:, :3] - n * np.sum(t[:, :3] * n, axis=1, keepdims=True))
    return u, np.cross(n, u) * np.sign(t[:, 3:4]), n
