"""Coppercap abdomen, millimetres, +Y up. Deterministic vertex-coloured shell and bristles."""

import numpy as np
import trimesh

from flockn.anatomy import loft, rgb, surface, unit

CENTER = np.array([0.0, 52.0, 52.0])
RADII = np.array([39.0, 34.0, 48.0])


def color(p):
    x = p[..., 0]
    z = p[..., 2]
    y = p[..., 1]
    t = (z - 52) / 48
    dorsal = y > 52
    c = np.broadcast_to(rgb("161c2f"), p.shape).copy()
    # Curving copper ribbons cross at the waist and flare toward both ends.
    ax = np.abs(x)
    at = np.abs(t)
    center = 2.0 + 23 * np.power(at, 1.22)
    ribbon = (np.abs(ax - center) < (3.4 + 2.0 * at)) & (at < 0.88) & dorsal
    c[ribbon] = rgb("cb4f18")
    # Four pointed, curved lanceolate gold leaves.
    for sign in (-1, 1):
        a = sign * t
        u = (a - 0.25) / 0.56
        centerleaf = 3 + 16 * np.clip(u, 0, 1) ** 1.15
        half = 5.2 * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.8
        leaf = (u > 0) & (u < 1) & (np.abs(ax - centerleaf) < half) & dorsal
        c[leaf] = rgb("f5b33d")
    for sx, sz in [(-25, 55), (25, 55), (0, 93)]:
        spot = dorsal & (((x - sx) / 5.1) ** 2 + ((z - sz) / 5.0) ** 2 < 1)
        c[spot] = rgb("ffe3bf")
    return c


def texture():
    """RGB atlas, equirectangular; seam is on the dark underside."""
    from PIL import Image

    w = h = 1024
    u = np.arange(w) / (w - 1)
    v = np.arange(h) / (h - 1)
    angle = (u - 0.5) * 2 * np.pi
    lat = (0.5 - v) * np.pi
    ca = np.cos(lat)[:, None]
    x = 39 * ca * np.sin(angle)[None, :]
    y = 52 + 34 * ca * np.cos(angle)[None, :]
    z = np.broadcast_to(52 + 48 * np.sin(lat)[:, None], (h, w))
    p = np.stack((x, y, z), axis=-1)
    c = color(p)
    # Periodic directional filaments, primarily aligned along the abdomen.
    streak = np.sin(
        2 * np.pi * (u[None, :] * 181 + 0.008 * np.sin(v[:, None] * 18))
    ) + 0.45 * np.sin(2 * np.pi * (u[None, :] * 317 + v[:, None] * 1.8))
    c = np.clip(c * (0.91 + 0.055 * streak[..., None]), 0, 1)
    return Image.fromarray(np.uint8(c * 255), "RGB")


def uvmap(p, faces):
    q = (p - CENTER) / RADII
    u = np.arctan2(q[:, 0], q[:, 1]) / (2 * np.pi) + 0.5
    v = 0.5 - np.arcsin(np.clip(q[:, 2], -1, 1)) / np.pi
    uv = np.stack((u, v), axis=1)[faces].copy()
    # Unwrap the underside seam per triangle; GLTF sampler repeats.
    for tri, face in zip(uv, faces):
        pole = np.linalg.norm(q[face, :2], axis=1) < 1e-8
        if pole.any():
            others = tri[~pole, 0].copy()
            if np.ptp(others) > 0.5:
                others[others < 0.5] += 1
            tri[~pole, 0] = others
            tri[pole, 0] = others.mean()
        elif np.ptp(tri[:, 0]) > 0.5:
            tri[tri[:, 0] < 0.5, 0] += 1
    return uv


def parts(game=False):
    m = trimesh.creation.icosphere(subdivisions=4 if game else 5, radius=1)
    p = m.vertices * RADII + CENTER
    normals = unit((p - CENTER) / (RADII**2))
    yield (
        "body_abdomen",
        "pattern",
        surface(p, m.faces, np.ones_like(p), normals),
        uvmap(p, m.faces),
    )
    rows = [
        (0, 44, 0, 12, 12, "241d21"),
        (0, 44, 12, 14, 13, "241d21"),
        (0, 46, 25, 19, 17, "161c2f"),
    ]
    yield "body_pedicel", "skin", loft(rows, N=20, axis="z")
    rng = np.random.default_rng(99371)
    n = 1100 if game else 4500
    q = rng.normal(size=(n, 3))
    q = unit(q)
    q = q[q[:, 1] > -0.35]
    p = CENTER + q * RADII
    normal = unit(q / RADII)
    direction = unit(
        normal * 0.7 + np.array([0, 0.12, 1.0]) * 0.5 + rng.normal(0, 0.12, normal.shape)
    )
    side = unit(np.cross(direction, normal + np.array([0.01, 0, 0])))
    length = rng.uniform(2.5, 6, len(p))
    width = rng.uniform(0.045, 0.11, len(p))
    verts = np.stack(
        [p - side * width[:, None], p + side * width[:, None], p + direction * length[:, None]],
        axis=1,
    )
    col = color(p)
    cols = np.repeat(col[:, None, :], 3, axis=1).reshape(-1, 3)
    ns = np.repeat(normal[:, None, :], 3, axis=1).reshape(-1, 3)
    yield (
        "body_bristles",
        "hair",
        surface(verts.reshape(-1, 3), np.arange(len(verts) * 3).reshape(-1, 3), cols, ns),
    )


def weights(name, p):
    return {"abdomen": 1.0}
