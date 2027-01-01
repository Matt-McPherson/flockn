"""Tideglass arms: millimetres, +Y up, forward -Z. Deterministic."""

from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from flockn import anatomy as a

ANGLES = (22.5, 67.5, 112.5, 157.5)


def centerline(side, i, t):
    q = np.deg2rad(side * ANGLES[i])
    radial = np.array([np.sin(q), np.cos(q), 0.0])
    base = np.array([40 * np.sin(q), -12 + 21 * np.cos(q), -74.0])
    # Each family has distinct reach and elevation; the return bends inward in 3D.
    reach = [104, 99, 93, 103][i]
    flare = [16, 28, 29, 20][i]
    sweep = [-19, -9, -7, -12][i]
    p = np.array(
        [
            base,
            base + radial * 8 + [0, -2, -21],
            base + radial * flare + [0, sweep * 0.45, -reach * 0.55],
            base + radial * (flare + 7) + [0, sweep, -reach * 0.85],
            base + radial * (flare + 2) + [0, sweep - 2, -reach],
            base + radial * (flare - 8) + [0, sweep - 1, -reach + 8],
            base + radial * (flare - 6) + [0, sweep + 1, -reach + 18],
        ]
    )
    return CubicSpline([0, 0.16, 0.45, 0.68, 0.82, 0.94, 1], p)(t)


def rad(t):
    return 11.5 * (1 - t) ** 0.9 + 1.1


@lru_cache(None)
def transported(side, i):
    ts = np.linspace(0, 1, 401)
    points = np.array([centerline(side, i, t) for t in ts])
    tangents = a.unit(np.gradient(points, axis=0))
    q = np.deg2rad(side * ANGLES[i])
    outward = np.array([np.sin(q), np.cos(q), 0.0])
    normals = [a.unit(outward - tangents[0] * np.dot(outward, tangents[0]))]
    for old, new in zip(tangents[:-1], tangents[1:]):
        v = np.cross(old, new)
        c = np.dot(old, new)
        prev = normals[-1]
        rotated = prev + np.cross(v, prev) + np.cross(v, np.cross(v, prev)) / (1 + c)
        normals.append(a.unit(rotated - new * np.dot(rotated, new)))
    return ts, tangents, np.array(normals)


def frame(side, i, t):
    ts, tangents, normals = transported(side, i)
    tangent = a.unit(np.array([np.interp(t, ts, tangents[:, j]) for j in range(3)]))
    normal = np.array([np.interp(t, ts, normals[:, j]) for j in range(3)])
    normal = a.unit(normal - tangent * np.dot(normal, tangent))
    across = a.unit(np.cross(tangent, normal))
    return tangent, normal, across


def arm(side, i, game):
    rings = []
    colors = []
    N = 10 if game else 16
    for t in np.linspace(0, 1, 27 if game else 55):
        _, normal, across = frame(side, i, t)
        ang = np.arange(N) * 2 * np.pi / N
        rr = rad(t)
        rings.append(
            centerline(side, i, t)
            + rr * (np.cos(ang)[:, None] * across + np.sin(ang)[:, None] * normal)
        )
        # Pale, copper-toned underside blends into indigo crown.
        light = np.clip((np.sin(ang) + 0.22) * 0.7, 0, 0.8)[:, None]
        dark = np.array([0.105, 0.135, 0.245])
        pale = np.array([0.67, 0.40, 0.32])
        colors.append(dark * (1 - light) + pale * light)
    soup = a.shell(rings, np.array(colors))[:, ::-1].copy()
    soup[:, :, 3:6] *= -1
    return soup


def cup(side, i, t, game):
    tangent, normal, across = frame(side, i, t)
    p = centerline(side, i, t) + normal * (rad(t) * 0.92)
    N = 10 if game else 16
    theta = np.arange(N) * 2 * np.pi / N
    # Root, raised lip, inward annulus and recessed dark center. Oriented outward.
    r = 2.1 + 1.5 * (1 - t)
    profiles = [(0.68, -0.35), (1, 0), (0.92, 0.85), (0.68, 0.9), (0.42, 0.05), (0.03, -0.12)]
    rings = [
        p
        + normal * (h * r * 0.5)
        + r * k * (np.cos(theta)[:, None] * across + np.sin(theta)[:, None] * tangent)
        for k, h in profiles
    ]
    colors = np.array(
        [a.rgb(x) for x in ["b78570", "d9b59d", "f2ddc5", "edcfb7", "ad8172", "77574e"]]
    )[:, None, :]
    return a.shell(rings, colors)


def lurepoint(side, t):
    return np.array(
        [
            side * (9 + 13 * t + 4 * np.sin(np.pi * t)),
            -15 - 19 * t - 8 * np.sin(np.pi * t),
            -72 - 178 * t,
        ]
    )


def parts(game=False):
    for side, tag in [(-1, "L"), (1, "R")]:
        for i in range(4):
            yield f"arm_{tag}_{i}", "skin", arm(side, i, game)
            yield (
                f"cups_{tag}_{i}",
                "cup",
                a.join([cup(side, i, t, game) for t in np.linspace(0.2, 0.9, 8 if game else 14)]),
            )
        rows = []
        for t in np.linspace(0, 1, 20 if game else 40):
            r = 1.5 + 4.2 * np.exp(-(((t - 0.94) / 0.07) ** 2))
            rows.append((lurepoint(side, t), r, r * 0.52, "a2c4c9"))
        yield f"lure_{tag}", "pearl", a.tube(rows, [0, 1, 0], N=8 if game else 12)


def bones():
    out = OrderedDict()
    for side, tag in [(-1, "L"), (1, "R")]:
        for i in range(4):
            parent = "head"
            for j in range(8):
                n = f"arm_{tag}_{i}_{j}"
                out[n] = (parent, tuple(centerline(side, i, j / 7)))
                parent = n
        parent = "head"
        for j in range(4):
            n = f"lure_{tag}_{j}"
            out[n] = (parent, tuple(lurepoint(side, j / 3)))
            parent = n
    return out


def weights(name, p):
    p = np.asarray(p)
    n = len(p)
    bits = name.split("_")
    tag = bits[1]
    side = -1 if tag == "L" else 1
    is_lure = bits[0] == "lure"
    count = 4 if is_lure else 8
    ts = np.linspace(0, 1, 161)
    path = np.array(
        [lurepoint(side, t) if is_lure else centerline(side, int(bits[2]), t) for t in ts]
    )
    idx = np.empty(n, int)
    for start in range(0, n, 2000):
        idx[start : start + 2000] = np.argmin(
            ((p[start : start + 2000, None, :] - path[None, :, :]) ** 2).sum(axis=2), axis=1
        )
    u = ts[idx] * (count - 1)
    lo = np.minimum(u.astype(int), count - 2)
    f = u - lo
    prefix = f"lure_{tag}" if is_lure else f"arm_{tag}_{bits[2]}"
    return {
        f"{prefix}_{j}": np.where(lo == j, 1 - f, 0) + np.where(lo + 1 == j, f, 0)
        for j in range(count)
    }


def pose(clip, u):
    p = 2 * np.pi * u
    rot = {}
    amp = {"Hover": 1.5, "Swim": 3, "Signal": 4.5}[clip]
    for side, tag in [(-1, "L"), (1, "R")]:
        for i in range(4):
            if clip == "Signal":
                spread = 22 * (1 - np.cos(p)) / 2
                q = np.deg2rad(side * ANGLES[i])
                rot[f"arm_{tag}_{i}_0"] = (spread * np.cos(q), -spread * np.sin(q), 0)
            for j in range(1, 8):
                rot[f"arm_{tag}_{i}_{j}"] = (
                    amp * np.sin(p - 0.3 * j + i * 0.3),
                    side * amp * 0.35 * np.sin(p - 0.25 * j),
                    side * amp * np.sin(p - 0.32 * j + i * 0.25),
                )
        for j in range(1, 4):
            rot[f"lure_{tag}_{j}"] = (3 * np.sin(p - 0.45 * j), 0, side * 2 * np.sin(p - 0.4 * j))
    return rot, {}
