"""Tideglass procedural facial assembly; world units are millimetres."""

from collections import OrderedDict

import numpy as np
import trimesh
from PIL import Image

from flockn import anatomy as a

SKIN = "1a2342"


def ellipsoid(center, scale, color, subdivisions):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1)
    return a.surface(m.vertices * np.asarray(scale) + center, m.faces, color)


def eye_mesh(center, side, game):
    # Forward/outward oriented hemisphere. Vertex colors form radial golden fibres.
    n = 48 if game else 96
    nr = 16 if game else 32
    axis = np.array([side, 0, -1]) / np.sqrt(2)
    right = np.array([1, 0, side]) / np.sqrt(2)
    up = np.array([0, 1, 0])
    vs = [center + 19 * axis]
    faces = []
    for j in range(1, nr + 1):
        r = j / nr
        for k in range(n):
            theta = 2 * np.pi * k / n
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            vs.append(center + 19 * (x * right + y * up + np.sqrt(max(0, 1 - r * r)) * axis))
    for k in range(n):
        faces.append((0, 1 + (k + 1) % n, 1 + k))
    for j in range(nr - 1):
        for k in range(n):
            q = (k + 1) % n
            A = 1 + j * n + k
            B = 1 + j * n + q
            C = 1 + (j + 1) * n + q
            D = 1 + (j + 1) * n + k
            faces.extend([(A, C, D), (A, B, C)])
    soup = a.surface(vs, faces, np.ones((len(vs), 3)))
    p = soup[:, :, :3] - center
    x = np.einsum("ijk,k->ij", p, right) / 19
    y = np.einsum("ijk,k->ij", p, up) / 19
    uv = np.stack(((x + 1) / 2, (1 - y) / 2), axis=-1)
    return soup, uv


def skin(tri):
    # Continuous world-space pigment: pale ventrum and broken copper crown bands.
    p = tri[:, :, :3]
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    vent = np.clip((-y - 4) / 33, 0, 1) ** 1.3
    base = np.array([0.105, 0.14, 0.255])
    cream = np.array([0.72, 0.52, 0.43])
    color = base[None, None, :] * (1 - vent[..., None]) + cream[None, None, :] * vent[..., None]
    wave = np.sin(z * 0.145 + 0.65 * np.sin(x * 0.08) + 0.28 * np.sin(y * 0.13))
    breakup = 0.5 + 0.5 * np.sin(x * 0.37 + z * 0.29) * np.sin(y * 0.41 - z * 0.17)
    band = np.clip((wave - 0.62) * 2.2, 0, 1) * (0.3 + 0.7 * breakup) * (1 - vent * 0.65)
    color = (
        color * (1 - band[..., None] * 0.66) + np.array([0.88, 0.39, 0.15]) * band[..., None] * 0.66
    )
    fleck = np.maximum(0, np.sin(x * 1.21 + z * 0.83) * np.sin(y * 1.07 - z * 1.31) - 0.65) * 1.4
    color = np.clip(color + fleck[..., None] * np.array([0.38, 0.20, 0.08]), 0, 1)
    tri[:, :, 6:9] = color
    return tri


def parts(game=False):
    sub = 2 if game else 3
    yield "skull", "skin", skin(ellipsoid([0, 0, -25], [67, 42, 65], SKIN, sub + 1))
    yield "face_web", "skin", skin(ellipsoid([0, -12, -69], [52, 30, 33], "25283e", sub + 1))
    for side, label in [(-1, "L"), (1, "R")]:
        c = np.array([side * 52, 8, -47.0])
        axis = np.array([side, 0, -1]) / np.sqrt(2)
        right = np.array([1, 0, side]) / np.sqrt(2)
        eye = c + axis * 12
        yield "socket_" + label, "skin", skin(ellipsoid(c, [27, 26, 24], "302c3a", sub + 1))
        mesh, uv = eye_mesh(eye, side, game)
        yield "eye_" + label, "eye", mesh, uv
        for name, angles, width in [
            ("lid", np.linspace(0, 2 * np.pi, 49), 2.8),
            ("brow", np.linspace(0.12, np.pi - 0.12, 25), 4.3),
        ]:
            rows = []
            for q in angles:
                p = eye + axis * 2 + right * (20.5 * np.cos(q)) + np.array([0, 21 * np.sin(q), 0])
                rows.append((p, width, width * 0.8, "514037" if name == "brow" else "39323a"))
            yield name + "_" + label, "skin", skin(a.tube(rows, axis, N=8 if game else 12))


def iris():
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    x = x / (n - 1) * 2 - 1
    y = 1 - y / (n - 1) * 2
    r = np.sqrt(x * x + y * y)
    t = np.arctan2(y, x)
    fibre = (
        0.5
        + 0.22 * np.sin(t * 89 + np.sin(t * 31) * 2)
        + 0.17 * np.sin(t * 137 + r * 17)
        + 0.11 * np.sin(t * 251 - r * 61)
    )
    rim = np.clip((1 - r) * 8, 0, 1)
    col = np.stack((0.68 + 0.32 * fibre, 0.48 + 0.48 * fibre, 0.09 + 0.25 * fibre), axis=-1) * rim[
        ..., None
    ] + np.array([0.10, 0.09, 0.08]) * (1 - rim[..., None])
    cool = np.clip((np.sin(t * 157 + r * 127) * np.sin(t * 83 - r * 191) - 0.75) * 3, 0, 1) * 0.26
    col = col * (1 - cool[..., None]) + np.array([0.38, 0.71, 0.78]) * cool[..., None]
    mid = 0.12 * np.cos(2 * np.pi * x / 0.95) - 0.03
    half = 0.18 * np.sqrt(np.clip(1 - (x / 0.73) ** 2, 0, 1))
    pupil = (abs(x) < 0.73) & (abs(y - mid) < half)
    col[pupil] = [0.006, 0.009, 0.014]
    return Image.fromarray((np.clip(col, 0, 1) * 255).astype("uint8"), "RGB")


def bones():
    return OrderedDict(
        (
            ("eye_" + label, ("head", (s * (52 + 12 / np.sqrt(2)), 8, -47 - 12 / np.sqrt(2))))
            for s, label in [(-1, "L"), (1, "R")]
        )
    )


def weights(name, p):
    return {name if name.startswith("eye_") else "head": np.ones(len(p))}


def pose(clip, u):
    phase = 2 * np.pi * u
    return {
        ("eye_" + label): (2 * np.sin(phase), s * 3 * np.sin(phase), 0)
        for s, label in [(-1, "L"), (1, "R")]
    }, {}
