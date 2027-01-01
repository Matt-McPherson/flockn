"""Tideglass: paired swimming frills and retracting photophores. Millimetres."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import bridge, ring, smooth, surface, unit

SEED = 71431
TAU = 2 * np.pi
SIDE = {"L": -1, "R": 1}
FINS = 31
LIGHTS = np.array(
    [12, 27, 42, 57, 72, 87, 102, 117, 132, 147, 162, 177, 192, 207, 221, 234, 245, 255]
)
PROFILE = np.array(
    [
        [-27, 1, 1, 0],
        [-24, 28, 23, 1],
        [-14, 58, 42, 2],
        [0, 77, 54, 3],
        [20, 87, 61, 5],
        [50, 95, 66, 6],
        [84, 99, 68, 7],
        [112, 98, 66, 8],
        [153, 92, 60, 9],
        [188, 82, 51, 10],
        [214, 69, 41, 11],
        [239, 53, 28, 12],
        [256, 36, 18, 13],
        [271, 15, 8, 15],
        [282, 4, 3, 18],
        [285, 0.6, 0.6, 20],
    ],
    float,
)
section = PchipInterpolator(PROFILE[:, 0], PROFILE[:, 1:])


def body(game):
    z = np.unique(np.r_[PROFILE[:, 0], np.linspace(-24, 282, 29 if game else 106)])[:, None]
    n = 36 if game else 100
    angle = np.linspace(-np.pi / 2, 3 * np.pi / 2, n + 1)[None, :]
    w, h, c = section(z).transpose(2, 0, 1)
    dw, dh, dc = section(z, 1).transpose(2, 0, 1)
    co, si = np.cos(angle), np.sin(angle)
    p = np.stack(np.broadcast_arrays(w * co, c + h * si, z), -1)
    no = unit(
        np.stack(np.broadcast_arrays(h * co, w * si, -h * co**2 * dw - w * si * (dc + dh * si)), -1)
    )
    p[:, -1] = p[:, 0]
    no[:, -1] = no[:, 0]
    uv = np.stack(np.broadcast_arrays((angle + np.pi / 2) / TAU, (z + 27) / 312), -1)
    a = (np.arange(len(z) - 1)[:, None] * (n + 1) + np.arange(n)).ravel()
    b = a + n + 1
    f = np.vstack([np.c_[a, a + 1, b + 1], np.c_[a, b + 1, b]])
    tri = surface(p.reshape(-1, 3), f, "ffffff", no.reshape(-1, 3))
    yield "dome", "dorsal", tri, uv.reshape(-1, 2)[f]
    for i, sgn in [(0, -1), (-1, 1)]:
        v = np.vstack([p[i, :-1], p[i, :-1].mean(0)])
        f = np.c_[np.arange(n), (np.arange(n) + 1) % n, np.full(n, n)]
        if sgn < 0:
            f = f[:, ::-1]
        yield "cap" + str(i), "skin", surface(v, f, "394665", np.tile([0, 0, sgn], (n + 1, 1)))


def seam(z, side):
    w, h, c = section(z).T
    return np.stack([side * w * 0.979, c - 0.095 * h, z], -1)


def photophore(z, side):
    w, h, c = section(z)
    return np.array([side * w * 0.989, c + 0.145 * h, z]), unit([side, 0.20, -section(z, 1)[0]])


def bones():
    d = {
        "root": (None, np.zeros(3)),
        "swim": ("root", np.array([0.0, 0, 63])),
        "head": ("swim", np.zeros(3)),
        "mantle": ("swim", np.array([0.0, 0, 12])),
    }
    for side, s in SIDE.items():
        for i, z in enumerate(np.linspace(0, 282, FINS)):
            d[f"fin{side}{i:02d}"] = ("mantle", seam(z, s))
        for i, z in enumerate(LIGHTS):
            d[f"lit{side}{i:02d}"] = ("mantle", photophore(z, s)[0])
    return d


def frill(side, s, game):
    m, k = (60, 5) if game else (162, 13)
    u = np.linspace(0, 1, m + 1)[:, None]
    v = np.r_[np.linspace(0, 0.969, k + 1), 1][None, :]
    z = 282 * u[:, 0]
    o = seam(z, s)[:, None, :]
    scallop = np.sin(TAU * (u * 5.4 + 0.04))
    width = (np.sin(np.pi * u) ** 0.49 * 35.5 + 1.35) * (1 + 0.095 * scallop)
    push = np.arctan(-section(z, 1)[:, 0, None]) * 0.74
    dy = (np.sin(TAU * (u * 4.8 + 0.11)) * 0.12 - 0.16 + 0.12 * u) * v**1.5
    p = o + np.stack([s * width * np.cos(push) * v, width * dy, width * np.sin(push) * v], axis=-1)
    norm = unit(np.cross(*np.gradient(p, axis=(0, 1)))) * s
    uv = np.stack(np.broadcast_arrays(u, v), -1)
    for label, start, stop in [("veil", 0, k), ("rim", k, k + 1)]:
        a = (np.arange(m)[:, None] * (k + 2) + np.arange(start, stop)).ravel()
        b = a + k + 2
        f = np.vstack([np.c_[a, b, b + 1], np.c_[a, b + 1, a + 1]])
        if s < 0:
            f = f[:, ::-1]
        tri = surface(p.reshape(-1, 3), f, "ffffff", norm.reshape(-1, 3))
        yield label + side, label, tri, uv.reshape(-1, 2)[f]


def pearl(z, s, game):
    center, normal = photophore(z, s)
    u = unit(np.cross([0, 1, 0], normal))
    v = np.cross(normal, u)
    n, m = (7, 3) if game else (14, 6)
    circ = ring(n)
    eq = circ @ np.stack((u, v))
    theta = np.linspace(-np.pi / 2, np.pi / 2, m + 2)[1:-1, None, None]
    orient = np.cos(theta) * eq + np.sin(theta) * normal
    ns = np.vstack([-normal, orient.reshape(-1, 3), normal])
    radius = 3.32 - 0.95 * smooth(145, 265, z)
    p = center + radius * ns
    f = [(0, 1 + (i + 1) % n, 1 + i) for i in range(n)]
    for i in range(m - 1):
        f.extend(bridge(i * n + 1, (i + 1) * n + 1, n))
    f.extend((len(p) - 1, len(p) - 1 - n + i, len(p) - 1 - n + (i + 1) % n) for i in range(n))
    return surface(p, f, "c3ffff", ns)


def parts(game):
    yield from body(game)
    for side, s in SIDE.items():
        yield from frill(side, s, game)
        for i, z in enumerate(LIGHTS):
            yield f"lit{side}{i:02d}", "glow", pearl(z, s, game)


def weights(name, p, uv):
    if name.startswith("lit"):
        return {name: 1.0}
    if name.startswith(("veil", "rim")):
        idx = uv[:, 0] * (FINS - 1)
        return {f"fin{name[-1]}{i:02d}": np.maximum(0, 1 - abs(idx - i)) for i in range(FINS)}
    return {"mantle": 1.0}


FPS = 30
FRAMES = {"Hover": 120, "Swim": 60, "Signal": 90}


def pose(clip, u):
    t = TAU * u
    swim = clip == "Swim"
    flash = clip == "Signal"
    b = np.sin(t)
    rot = {
        "swim": [3.6 * b, 4.5 * np.sin(t + 0.4), 4 * np.sin(t - 0.2)],
        "mantle": [-2.4 * np.sin(t + 0.52), -2.2 * b, 0],
        "head": [3 * np.sin(t + 0.4), 6 * np.sin(t - 0.7), 2.5 * b],
    }
    tr = {"swim": [3 * np.cos(t), 10 * b, 6 * np.sin(2 * t) if swim else 0]}
    if flash:
        rot["swim"][2] += 8 * np.sin(t)
    for side, s in SIDE.items():
        for i in range(FINS):
            v = i / (FINS - 1)
            amp = (33 if swim else 27 if flash else 22) * (0.65 + 0.35 * np.sin(v * np.pi))
            angle = amp * np.sin(TAU * 2.65 * v - t * (3 if swim or flash else 2) + s * 0.17)
            rot[f"fin{side}{i:02d}"] = [0, 0, s * (angle + (9 * b if flash else 0))]
        for i, z in enumerate(LIGHTS):
            q = 0.5 + 0.5 * np.cos(t * (3 if flash else 2) - TAU * z / 151)
            pulse = q ** (1.65 if flash else 1.1)
            tr[f"lit{side}{i:02d}"] = photophore(z, s)[1] * (
                (pulse - 1) * (4.2 if flash else 2.8) + 0.27
            )
    return rot, tr
