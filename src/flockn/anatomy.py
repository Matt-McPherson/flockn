"""Parametric sections, tubes and feathers. Corners: position, normal, sRGB."""

from functools import lru_cache

import numpy as np
import trimesh


@lru_cache(None)
def rgb(s):
    return np.array(list(bytes.fromhex(s))) / 255.0


def unit(p):
    return np.asarray(p) / np.maximum(1.0e-14, np.linalg.norm(p, axis=-1, keepdims=True))


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * np.expand_dims(t, -1)


def grad(t, *stops):
    colors = np.array([rgb(s) for s in stops[1::2]])
    return np.stack([np.interp(t, stops[::2], c) for c in colors.T], axis=-1)


def join(bits):
    return np.concatenate(bits)


def mirror(p):
    r = p[:, ::-1].copy()
    r[:, :, [0, 3]] *= -1
    return r


def pair(p):
    return join([p, mirror(p)])


def surface(verts, faces, cols, normals=None):
    v = np.asarray(verts)
    f = np.asarray(faces, dtype=np.int32)
    if normals is None:
        normals = trimesh.Trimesh(v, f, process=False).vertex_normals
    c = rgb(cols) if isinstance(cols, str) else np.asarray(cols)
    return np.column_stack((v, unit(normals), np.broadcast_to(c, v.shape)))[f]


def bridge(a, b, N):
    f = []
    for i in range(N):
        j = (i + 1) % N
        f.extend([(a + i, a + j, b + j), (a + i, b + j, b + i)])
    return f


@lru_cache(None)
def ring(N):
    # Unit circle in angular order, rotated into each section's local plane.
    angle = np.linspace(0, 2 * np.pi, N, endpoint=False)
    return np.column_stack((np.cos(angle), np.sin(angle)))


def shell(rings, colors):
    """Loft oriented stations in their authored order and close the poles."""
    r = np.asarray(rings)
    n = len(r[0])
    m = len(r)
    v = np.vstack((r.reshape(-1, 3), r[0].mean(axis=0), r[-1].mean(axis=0)))
    c = np.broadcast_to(colors, r.shape)
    c = np.vstack((c.reshape(-1, 3), c[0].mean(axis=0), c[-1].mean(axis=0)))
    f = []
    for k in range(m - 1):
        f.extend(bridge(k * n, (k + 1) * n, n))
    for j in range(n):
        i = (j + 1) % n
        f.extend([(m * n, i, j), (m * n + 1, (m - 1) * n + j, (m - 1) * n + i)])
    return surface(v, f, c)


def loft(rows, N=12, axis="y"):
    """Ring location XYZ, U/V radii, color. Stations ordered along +axis."""
    U, V = {"y": ([1, 0, 0], [0, 0, -1]), "z": ([1, 0, 0], [0, 1, 0]), "x": ([0, 1, 0], [0, 0, 1])}[
        axis
    ]
    u, v = ring(N).T
    rr = []
    cc = []
    for x, y, z, w, d, tone in rows:
        rr.append([x, y, z] + np.outer(w * u, U) + np.outer(d * v, V))
        cc.append(rgb(tone) if isinstance(tone, str) else tone)
    return shell(rr, np.array(cc)[:, None, :])


def tube(rows, span, N=8):
    """Tapered curved tube: (point,width,thickness,tint) stations."""
    path = np.array([r[0] for r in rows], float)
    axis = unit(np.gradient(path, axis=0))
    normal = unit(np.cross(axis, span))
    side = np.cross(normal, axis)
    u, v = ring(N).T
    rr = []
    cc = []
    for i, (p, w, d, c) in enumerate(rows):
        rr.append(path[i] + np.outer(w * u, side[i]) + np.outer(d * v, normal[i]))
        cc.append(rgb(c) if isinstance(c, str) else c)
    return shell(rr, np.array(cc)[:, None, :])


def inset(soup, field, colors):
    """Split a vertex tint region *on the shell* without cards or a second skin."""
    data = np.concatenate((soup, np.broadcast_to(colors, soup[:, :, :3].shape)), axis=2)
    full = field.min(axis=1) >= 0
    none = field.max(axis=1) < 0
    result = [soup[none], data[full][:, :, [0, 1, 2, 3, 4, 5, 9, 10, 11]]]
    for face, dist in zip(data[~(full | none)], field[~(full | none)]):
        for inside in (False, True):
            outline = []
            for i, j in [(-1, 0), (0, 1), (1, 2)]:
                if (dist[i] >= 0) != (dist[j] >= 0):
                    outline.append(mix(face[i], face[j], dist[i] / (dist[i] - dist[j])))
                if (dist[j] >= 0) == inside:
                    outline.append(face[j])
            p = np.array(outline)
            p[:, 3:6] = unit(p[:, 3:6])
            if inside:
                p[:, 6:9] = p[:, 9:12]
            result.append(np.stack([p[[0, i, i + 1], :9] for i in range(1, len(p) - 1)]))
    return join(result)


BROAD = [(0.09, 0.56), (0.38, 0.96), (0.73, 0.93), (0.92, 0.56)]
SHARP = [(0.07, 0.48), (0.33, 1.0), (0.64, 0.80), (0.865, 0.42), (0.965, 0.16)]
SHORT = [(0.15, 0.73), (0.56, 1.0), (0.87, 0.62)]
PINION = [(0.055, 0.43), (0.27, 0.89), (0.53, 1.0), (0.76, 0.88), (0.915, 0.56), (0.984, 0.23)]
MARKED = [(0.06, 0.47), (0.35, 0.94), (0.62, 1.0), (0.742, 0.91), (0.875, 0.73), (0.968, 0.38)]


def feather(start, end, span, width, depth, arc, stops, N=8, profile=BROAD, spot=False, kink=0.0):
    """A tapered lens following a quadratic arc. Kink flicks the tip up."""
    start, end, arc = map(np.asarray, (start, end, arc))
    d = unit(end - start)
    side = unit(span - np.dot(d, span) * d)
    pts = [start]
    cols = [grad(0, *stops)]
    fs = []
    normals = [-d]
    field = [-2.0]
    for t, r in MARKED if spot else profile:
        bend = 4 * t * (1.0 - t)
        p = mix(start, end, t) + bend * arc + np.array([0.0, kink * t**4, 0.0])
        along = unit(end - start + 4 * (1.0 - 2.0 * t) * arc + [0.0, 4 * kink * t**3, 0.0])
        up = unit(np.cross(along, side))
        w = np.cross(up, along)
        idx = len(pts)
        col = grad(t, *stops)
        for x, y in ring(N):
            pts.append(p + r * (x * width * w + y * depth * up))
            normals.append(unit(0.81 * x * w + 1.38 * y * up + 0.56 * (t - 0.47) * along))
            cols.append(col * (1.0 - 0.157 * x * x + 0.026 * x))
            field.append(1.0 - ((t - 0.742) / 0.086) ** 2 - (x / 0.635) ** 2)
        if idx == 1:
            fs.extend((0, 1 + (j + 1) % N, 1 + j) for j in range(N))
        else:
            fs.extend(bridge(idx - N, idx, N))
    fs.extend((idx + j, idx + (j + 1) % N, len(pts)) for j in range(N))
    pts.append(end + [0, kink, 0])
    cols.append(grad(1, *stops))
    normals.append(d)
    field.append(-2.0)
    s = surface(pts, fs, np.clip(cols, 0.0, 1.0), normals)
    if spot:
        s = inset(s, np.array(field)[np.asarray(fs)], rgb("fff8ee"))
    return s
