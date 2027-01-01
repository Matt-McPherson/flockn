"""Independent closed ring cages; per-part high-to-low ray projection.

No surface search can jump to a neighbouring feather, the opposite toe or jaw.
Supplied centres define a cage's ray field (one point, or a curved medial rail).
The same field transfers the real source JOINTS / WEIGHTS, not a nearest bone.
"""

from dataclasses import dataclass

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .gltf_io import frame, mix, sample, srgb, unit


@dataclass
class Surface:
    q: dict
    f: np.ndarray
    mat: int

    @property
    def tri(self):
        return self.q["p"][self.f]

    def __getitem__(self, key):
        return Surface(self.q, self.f[key], self.mat)


def grid(n):
    return 2 * np.pi * np.arange(n) / n


def ring(o, u, v, n):
    a = grid(n)[:, None]
    return np.array(o) + np.cos(a) * u + np.sin(a) * v


def locate(cast, src, p, center):
    v = p - center
    f, w, t = cast.cast(src.tri, center + v * 2.2, -v)
    # Reject through-projections onto the opposite wall of a hollow shape.
    f[t > 2.18] = -1
    return f, w, t


def uv_samples(coords, faces, width, height):
    """Rasterize the actual low triangles into atlas pixel centres, not vertices."""
    uv = coords[faces] * [width - 1, height - 1]
    x0 = np.maximum(0, np.ceil(uv.min(1) - 1e-6).astype(int))
    x1 = np.floor(uv.max(1) + 1e-6).astype(int)
    size = x1 - x0 + 1
    length = np.prod(size, 1)
    ii = np.repeat(np.arange(len(faces)), length)
    a = np.arange(len(ii)) - np.repeat(np.cumsum(length) - length, length)
    xy = x0[ii] + np.column_stack((a % size[ii, 0], a // size[ii, 0]))
    u = uv[:, 1] - uv[:, 0]
    v = uv[:, 2] - uv[:, 0]
    p = xy - uv[ii, 0]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    d = cross(u, v)[ii]
    s = cross(p, v[ii]) / d
    t = cross(u[ii], p) / d
    w = np.column_stack((1.0 - s - t, s, t))
    ok = w.min(axis=1) >= -1e-6
    return xy[ok], faces[ii[ok]], w[ok]


def skin(src, p, f, w):
    q = src.q
    ids = np.unique(q["j"][src.f][q["w"][src.f] > 0])
    if len(ids) == 1:
        # Rigid within the complete source part, including unseen cap pixels.
        j = np.zeros((len(p), 4), int)
        v = np.zeros_like(j, float)
        j[:, 0] = ids[0]
        v[:, 0] = 1
        return j, v, 0
    valid = f >= 0
    indices = src.f[f]
    w = w.astype(float)
    if not valid.all():
        pool = np.unique(src.f)
        idx = cKDTree(q["p"][pool]).query(p[~valid])[1]
        indices[~valid] = pool[idx, None]
        w[~valid] = [1, 0, 0]
    # Accumulate duplicate bone influences before keeping the largest four.
    J = q["j"][indices].reshape(len(p), -1)
    W = (q["w"][indices] * w[:, :, None]).reshape(len(p), -1)
    weights = np.zeros((len(p), 1 + J.max()))
    np.add.at(weights, (np.arange(len(p))[:, None], J), W)
    j = np.zeros((len(p), 4), int)
    v = np.zeros_like(j, float)
    top = np.argsort(-weights, axis=1)[:, :4]
    j[:, : top.shape[1]] = top
    v[:, : top.shape[1]] = np.take_along_axis(weights, top, axis=1)
    v[v < 1.0e-5] = 0
    j[v == 0] = 0
    v /= v.sum(1, keepdims=True)
    return j, v, int(np.sum(~valid))


def regularize(j, v, n, child, amount, stiffness):
    """Blended two-bone hinge: remove ring outliers and retain minimum child motion."""
    (parent,) = set(j[v > 0]) - {child}
    f = (v * (j == child)).sum(1)
    r = f[1:-1].reshape(-1, n)
    r += amount * (r.mean(1, keepdims=True) - r)
    f += stiffness * (1.0 - f)
    f[f > 0.99999] = 1.0
    j[:, :2] = [child, parent]
    v[:, :2] = np.c_[f, 1.0 - f]
    j[v == 0] = 0


def tangents(p, n, uv, f):
    """Angle-weighted frame. The GLB carries these exact tangents, including its UV cuts."""
    delta = p[f[:, 1:]] - p[f[:, 0, None]]
    d = uv[f[:, 1:]] - uv[f[:, 0, None]]
    tu, tv = np.linalg.solve(d, delta).transpose(1, 0, 2)
    t = np.zeros_like(p)
    b = np.zeros_like(p)
    for a in range(3):
        j = f[:, a]
        u = unit(p[f[:, (a + 1) % 3]] - p[j])
        v = unit(p[f[:, (a + 2) % 3]] - p[j])
        ang = np.arccos(np.clip((u * v).sum(1), -1, 1))[:, None]
        np.add.at(t, j, unit(tu) * ang)
        np.add.at(b, j, unit(tv) * ang)
    t = unit(t - n * (n * t).sum(1, keepdims=True))
    sign = np.sign((np.cross(n, t) * b).sum(1))
    assert np.all(sign != 0) and np.allclose(np.linalg.norm(t, axis=1), 1)
    return np.c_[t, sign]


class Cages:
    def __init__(self, cast):
        self.cast = cast
        self.jobs = []

    def shell(self, name, src, start, rings, end, centers, wh, fit=0.0, bias=1.0, hinge=None):
        rings = np.asarray(rings)
        m, n, _ = rings.shape
        xyz = np.vstack([start, rings.reshape(-1, 3), end])
        com = np.asarray(centers)
        if com.ndim == 1:
            com = np.broadcast_to(com, xyz.shape)
        else:
            assert com.shape == (m, 3)
            com = np.vstack([com[0], np.repeat(com, n, 0), com[-1]])
        hits, w, t = locate(self.cast, src, xyz, com)
        j, v, miss = skin(src, xyz, hits, w)
        if hinge:
            regularize(j, v, n, *hinge)
        if fit:
            level = np.where(hits < 0, 1.0, np.clip(2.2 - t, 0.57, 1.47))
            xyz = com + (xyz - com) * ((1 - fit) + fit * level[:, None]) * bias
        # Orient a connected closed mesh first. UV seam cuts do not change its normals.
        count = m * n + 2
        endID = count - 1
        rows = np.arange(1, 1 + m * n).reshape(m, n)
        rows = np.c_[rows, rows[:, 0]]
        remap = np.r_[np.zeros(n, int), rows.ravel(), np.full(n, endID, int)]
        uv = np.vstack(
            [
                np.c_[(np.arange(n) + 0.5) / n, np.zeros(n)],
                np.c_[
                    np.tile(np.arange(n + 1) / n, m),
                    np.repeat(np.arange(1, m + 1) / (m + 1), n + 1),
                ],
                np.c_[(np.arange(n) + 0.5) / n, np.ones(n)],
            ]
        )
        tris = []
        for i in range(n):
            a = n + i
            tris.append((i, a + 1, a))
            for _ in range(m - 1):
                b = a + n + 1
                tris.extend([(a, a + 1, b + 1), (a, b + 1, b)])
                a = b
            tris.append((len(uv) - n + i, a, a + 1))
        triangles = np.array(tris)
        mesh = trimesh.Trimesh(xyz, remap[triangles], process=False)
        if mesh.volume < 0:
            triangles = triangles[:, ::-1]
            mesh.invert()
        assert (
            mesh.volume > 0
            and mesh.is_winding_consistent
            and mesh.is_watertight
            and mesh.area_faces.min() > 1e-5
        ), name
        normal = mesh.vertex_normals[remap]
        t = tangents(xyz[remap], normal, uv, triangles)
        geom = (xyz[remap], normal, uv, j[remap], v[remap], triangles, t)
        self.jobs.append(
            {"name": name, "src": src, "wh": wh, "geom": geom, "com": com[remap], "miss": miss}
        )

    def round(self, name, source, origin, u, v, axis, n, m, wh, fit=0.86, bias=1.018, hinge=None):
        o = np.asarray(origin)
        ax = np.asarray(axis)
        u = np.asarray(u)
        v = np.asarray(v)
        rings = [
            ring(o - ax * np.cos(a), u * np.sin(a), v * np.sin(a), n)
            for a in np.linspace(0, np.pi, m + 2)[1:-1]
        ]
        self.shell(name, source, o - ax, rings, o + ax, o, wh, fit, bias, hinge)

    def _tile(self, job, w, h):
        src = job["src"]
        p, n, uv, _, _, faces, tang = job["geom"]
        xy, g, bary = uv_samples(uv, faces, w, h)
        xyz = mix(p[g], bary)
        com = mix(job["com"][g], bary)
        hit, weights, _ = locate(self.cast, src, xyz, com)
        ok = hit >= 0
        ij = xy[ok]
        tri = src.f[hit[ok]]
        q = src.q
        color = mix(q["c"][tri], weights[ok])
        if q["tex"] is not None:
            color *= sample(q["tex"], mix(q["uv"][tri], weights[ok]))
        # Convert the real high-poly shading normal to the low triangle's frame.
        # Bias toward the envelope on steep overhangs (no inverted normal maps).
        normal = unit(mix(q["n"][tri], weights[ok]))
        fn = unit(mix(n[g[ok]], bary[ok]))
        axes = frame(fn, mix(tang[g[ok]], bary[ok]))
        local = np.column_stack([(normal * e).sum(1) for e in axes])
        alpha = [0.61, 0.52, 0.25][src.mat]
        local = unit(alpha * local + np.array([0, 0, 1.0 - alpha]))
        local[:, 2] = np.maximum(0.24, local[:, 2])
        local = unit(local)
        assert len(ij) > 0, job["name"]
        # Fill holes and unused cap wedges by nearest valid texel WITHIN THIS TILE.
        rgb = np.full((h, w, 6), -1.0, dtype="f")
        rgb[ij[:, 1], ij[:, 0]] = np.c_[np.maximum(color, 0), local]
        blank = rgb[:, :, 0] < 0
        if blank.any():
            ind = distance_transform_edt(blank, return_distances=False, return_indices=True)
            rgb = rgb[tuple(ind)]
        return rgb, float(ok.mean())

    def pack(self, res, pad):
        for pct in range(100, 39, -2):
            heights = np.zeros(res, dtype=int)
            rects = {}
            for job in sorted(self.jobs, key=lambda j: -j["wh"][1]):
                w, h = [round(pct * d / 100) + 2 * pad for d in job["wh"]]
                if w > res:
                    break
                spans = np.lib.stride_tricks.sliding_window_view(heights, w).max(1)
                x = int(spans.argmin())
                y = int(spans[x])
                if h + y > res:
                    break
                heights[x : x + w] = y + h
                rects[job["name"]] = (x + pad, y + pad, w - 2 * pad, h - 2 * pad)
            else:
                return rects, pct
        raise ValueError("insufficient atlas space")

    def bake(self, res=1024, pad=6, ss=2):
        rects, pct = self.pack(res, pad)
        print(
            f"Bake: {len(rects)} parts / {res}², {pct}% tile scale, halo {pad}px, {ss}x{ss}",
            flush=True,
        )
        atlas = np.zeros((res, res, 3), dtype="u1")
        normals = np.empty_like(atlas)
        normals[:] = [128, 128, 255]
        tiles = {}
        groups = [[] for _ in range(3)]
        offset = [0] * 3
        for job in self.jobs:
            src = job["src"]
            name = job["name"]
            x, y, w, h = rects[name]
            m = src.mat
            data, hits = self._tile(job, w * ss, h * ss)
            data = data.reshape(h, ss, w, ss, 6).mean((1, 3))
            rgb = srgb(data[:, :, :3])
            normal = np.rint((unit(data[:, :, 3:]) + 1) * 127.5).astype("u1")
            for dst, tile in [(atlas, rgb), (normals, normal)]:
                dst[y - pad : y + h + pad, x - pad : x + w + pad] = np.pad(
                    tile, ((pad, pad), (pad, pad), (0, 0)), mode="edge"
                )
            p, n, uv, j, v, f, tang = job["geom"]
            uv = (uv * [w - 1, h - 1] + [x + 0.5, y + 0.5]) / res
            tiles[name] = {
                "rect": rects[name],
                "material": m,
                "first": offset[m],
                "vertices": len(p),
                "triangles": len(f),
                "sourceFaces": len(src.f),
                "rayCoverage": round(hits, 5),
                "weightFallbacks": job["miss"],
            }
            groups[m].append((p, n, uv, j, v, f + offset[m], tang))
            offset[m] += len(p)
        return (
            [tuple(map(np.concatenate, zip(*g))) for g in groups],
            Image.fromarray(atlas),
            Image.fromarray(normals),
            tiles,
        )
