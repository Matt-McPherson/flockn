"""Seeded nuchal locks, flyaways, poll fringe and dock; no external hair assets."""

from math import cos, pi, sin, tau

import numpy as np
from contract import SEED, TAIL, at
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn.anatomy import bridge, ring, smooth, unit

crest = PchipInterpolator(
    [119, 135, 154, 173, 197, 222, 249, 275, 302, 324, 341, 365, 383, 408, 430],
    [40, 38, 42, 46, 55, 69, 87, 106, 126, 139, 141, 148, 157, 173, 175],
)
dock = CubicSpline(
    np.linspace(0, 1, 10),
    np.array(
        [
            at(*p)
            for p in [
                (630, 184),
                (661, 197),
                (682, 226),
                (696, 273),
                (703, 323),
                (715, 366),
                (727, 404),
                (744, 436),
                (765, 457),
                (791, 463),
            ]
        ]
    ),
)
T = 9
M = 9


def bones():
    d = {}
    p = "hips"
    for i in range(T):
        k = "tail%02d" % i
        d[k] = (p, dock(i / T))
        p = k
    for i in range(M):
        u = 141 + i * 22
        d["mane%02d" % i] = (
            "head" if u < 154 else "crest" if u < 220 else "neck" if u < 295 else "chest",
            at(u, crest(u)),
        )
    d["forelock"] = ("head", at(126, 39))
    return d


def swing(k, t, m, moves):
    a = {"Idle": 0, "Walk": 0.22, "Trot": 0.45, "Canter": 0.73, "Gallop": 1.0}[k]
    u = tau * t
    for i in range(T):
        v = u - 0.54 * i
        swish = 4.7 * (0.5 + 0.5 * cos(v - 1.7)) ** 5 * sin(2 * v - 2.8)
        m["tail%02d" % i] = (
            -a * (8 if i < 3 else 2.2) + (1.6 * a + 0.45) * sin(v + 0.6),
            1.5 * sin(v - 0.67),
            (1.8 + 1.1 * a) * sin(v) + swish,
        )
    for i in range(M):
        v = u - 0.51 * i + 0.22 * cos(1.5 * i)
        m["mane%02d" % i] = (
            -1.5 - 6 * a + (1.1 + 3 * a) * sin(2 * v + 0.4),
            1.4 * cos(v),
            (1 + 2.2 * a) * sin(v),
        )
    m["forelock"] = (1.2 * cos(u), 2 * sin(u + 0.4), -1.0 + 2 * sin(u))


def lock(path, width, depth, span, n, tint):
    # Swept ellipse including a pair of small end caps. Each lock has its own UVs.
    a = unit(np.gradient(path, axis=0))
    e = unit(np.cross(a, span))
    g = np.cross(e, a)
    u, v = ring(n).T
    rv = (width[:, None] * u)[:, :, None] * g[:, None, :] + (depth[:, None] * v)[:, :, None] * e[
        :, None, :
    ]
    p = path[:, None, :] + rv
    m = len(path)
    t = np.linspace(0, 1, m)
    c = (
        np.array([0.94, 0.93, 1.0])
        * tint
        * (0.94 + 0.08 * np.cos(4 * u + 1.8))[None, :, None]
        * (0.68 + 0.36 * np.sin(t * 2.4))[:, None, None]
    )
    c[..., 0] += t[:, None] ** 2 * 0.025
    f = []
    for j in range(m - 1):
        f.extend(bridge(j * n, (j + 1) * n, n))
    for j in range(n):
        k = (j + 1) % n
        f.extend([[n * m, k, j], [n * m + 1, (m - 1) * n + j, (m - 1) * n + k]])
    norm = unit(
        (u / width[:, None])[:, :, None] * g[:, None, :]
        + (v / depth[:, None])[:, :, None] * e[:, None, :]
    )
    p = np.vstack([p.reshape(-1, 3), path[0], path[-1]])
    norm = np.vstack([norm.reshape(-1, 3), -a[0], a[-1]])
    c = np.vstack([c.reshape(-1, 3), c[0].mean(0), c[-1].mean(0)])
    # Cylindrical projection with a deliberate seam along the inward side.
    uv = np.c_[np.tile(np.arange(n) / n, m), np.repeat(t, n)]
    uv = np.vstack([uv, [0.5, 0], [0.5, 1]])
    f = np.asarray(f)
    tri = np.c_[p, norm, c][f]
    uv = uv[f]
    edge = np.ptp(uv[:, :, 0], axis=1) > 0.68
    uv[:, :, 0] += edge[:, None] & (uv[:, :, 0] < 0.2)
    return tri, uv


def sections(game):
    rng = np.random.default_rng(SEED)
    rnd = rng.uniform

    def shape(kind, dense, fine):
        if kind == "tail":
            return (
                (9, 5)
                if game and dense
                else (8, 3)
                if game
                else (21, 8)
                if dense
                else (14, 3 if fine else 5)
            )
        return (
            (9, 5)
            if game and dense
            else (8, 3)
            if game
            else (17, 7)
            if dense
            else (14, 3 if fine else 5)
        )

    def emit(name, group, data):
        tri, uv = map(np.concatenate, zip(*data))
        return name, group, tri, uv

    # Tight, darker core, separated curved ribbons at the edges and fine, uneven ends.
    stack = []
    for j in range(280):
        dense = j < 16
        fine = j >= 82
        theta = 2.39996 * j
        fac = (j / 16) ** 0.5 * 0.77 if dense else rnd(0.65, 1.06 if not fine else 1.28)
        nm, n = shape("tail", dense, fine)
        amp = rnd(1.5, 10) if dense else rnd(4, 19)
        phase = rnd(0, tau)
        length = rnd(0.79, 1.03) if dense else rnd(0.65, 1.11)
        lift = rnd(-85, 74)
        size = rnd(31, 54) if dense else rnd(0.48, 2.2) if fine else rnd(5.4, 16)
        tone = rnd(17, 32) if dense else rnd(23, 54)
        fade = rnd(0.86, 1.12)
        if game and (j >= 40 or 11 <= j < 16):
            continue
        t = np.linspace(0, 1, nm)
        s = t * length
        axis = dock(s)
        right = np.array([1.0, 0.0, 0.0])
        up = unit(np.cross(unit(dock(s, 1)), right))
        width = np.interp(s, [0, 0.1, 0.25, 0.52, 0.73, 1.1], [25, 51, 86, 86, 105, 168])
        a = theta + 0.3 * np.sin(5 * s + phase)
        axis += (
            np.outer(width * fac * np.cos(a), right)
            + (width * fac * np.sin(a) + lift * t**3)[:, None] * up
        )
        axis[:, 0] += amp * t * np.sin(20 * s + phase)
        axis[:, 2] += amp * t * np.cos(22 * s + phase)
        w = size * (0.6 + 0.52 * np.sin(t * 2.96)) * (1.0 - 0.976 * t**3.2)
        stack.append(lock(axis, w, w * 0.77, right, n, tone * fade / 255))
    yield emit("dock", "tail", stack)
    # Interleave broad under-locks with breaking strands, swept toward the withers.
    for g in range(M):
        stack = []
        for j in range(33):
            dense = j < 4
            fine = j >= 10
            nm, n = shape("mane", dense, fine)
            u0 = 141 + 22 * g + rnd(-10, 10)
            phase = rnd(0, tau)
            side = -1.0 if j % 4 else 1.0
            span = rnd(45, 90) * (1 - 0.44 * (g / 8) ** 3)
            fall = rnd(11, 27) if dense else rnd(-6, 30)
            lift = rnd(4, 8) if dense else rnd(4, 17 if fine else 11)
            x0 = rnd(-13, 13)
            size = rnd(22, 32) if dense else rnd(0.46, 1.74) if fine else rnd(3, 12)
            tone = rnd(15, 30) if dense else rnd(20, 47)
            wave = rnd(0.8, 3.4) if fine else rnd(0.55, 1.9)
            if game and (j >= 8 or j == 3):
                continue
            t = np.linspace(0, 1, nm)
            u = u0 + span * t
            v = (
                crest(u)
                + 4 * (1 - t) ** 5
                - lift * np.sin(t * pi * 0.94)
                + fall * t * t
                + wave * t * np.sin(10 * t + phase)
            )
            x = (
                x0
                + side * (41 + 2.65 * max(0, fall) + 6 * g) * np.sin(t * 1.55)
                + t * 6 * np.sin(7 * t + phase)
            )
            path = np.c_[x, (568 - v) * 3.82, (u - 430) * 3.82]
            w = size * (0.65 + 0.51 * np.sin(t * pi)) * (1 - 0.97 * t**1.8)
            stack.append(lock(path, w, w * 0.72, [1, 0, 0], n, tone / 255))
        yield emit("crest%02d" % g, "mane%02d" % g, stack)
    stack = []
    for i in range(65):
        dense = i < 8
        fine = i > 19
        nm, n = shape("fringe", dense, fine)
        side = 1 if i % 3 else -1
        end = side * rnd(47, 108)
        j = rnd(-17, 17)
        length = rnd(56, 75)
        d = rnd(-2, 2)
        tone = rnd(16, 43)
        size = rnd(12, 21) if dense else rnd(0.6, 1.75) if fine else rnd(4, 9)
        if game and i >= 13:
            continue
        t = np.linspace(0, 1, nm)
        u = 129 - 21 * np.sin(t * 2.1) - (length - 53) * t**1.5 + d * t
        v = 42 - 10 * np.sin(4 * t) + (length - 46) * t**2
        x = j + end * t**1.46 + 4 * np.sin(t * 8 + i)
        path = np.c_[x, (568 - v) * 3.82, (u - 430) * 3.82]
        w = size * (0.86 + 0.22 * np.sin(pi * t)) * (1 - 0.97 * t**1.9)
        stack.append(lock(path, w, w * 0.51, [1, 0, 0], n, tone / 255))
    yield emit("fringe", "forelock", stack)


def weights(group, p, t, face):
    if group == "tail":
        a = np.clip((TAIL[1] - p[:, 1]) / (3.82), -60, 350)
        key = np.interp(a, [0, 13, 42, 89, 139, 182, 220, 252, 273], np.arange(T))
        return {"tail%02d" % i: np.maximum(0, 1 - abs(key - i)) for i in range(T)}
    w = smooth(0.09, 0.92, t)
    if group == "forelock":
        return {"head": 1 - w, group: w}
    root = bones()[group][1]
    anchor = np.broadcast_to(root, (len(p), 3)).copy()
    out = {k: v * (1 - w) for k, v in face.weights("body", anchor).items()}
    out[group] = w
    return out
