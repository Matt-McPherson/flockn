"""Basalt Drake right patagium. +X right, +Y up, -Z rostral.

The fan shares actual rail vertices across panels. Branching capillaries are
sculpted into the fan's cross-sections, not floating decals. Each joint weight
on a boundary is copied from the corresponding spar, including the inner arm.
"""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from dragon import ELBOW, SHOULDER, WRIST, V, X, Y, Z
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from flockn.anatomy import mix, rgb, ring, shell, smooth, surface, unit

SEED = 1871
JOINTS = ("body", "shoulder", "elbow", "wrist", "ray0", "ray1", "ray2", "ray3")
MATERIALS = {
    "sail": "rust hide, double sided",
    "hook": "keratin",
    "ray": "basalt",
    "arm": "basalt",
    "knuckles": "basalt",
}
# Spread the fingers outboard and aft in the XZ plane; Y only contributes
# a little dihedral and the soft camber between each pair of fingers.
U = X
FORWARD = unit(np.cross(Y, U))
N = np.cross(U, FORWARD)
T = np.linspace(0, 1, 33)
J = np.eye(len(JOINTS))


def plane(span, chord, relief):
    return span * U + chord * FORWARD + relief * N


# The four phalanges open around a common carpal pivot. Triples in fan space.
CURVES = [
    [(452, -26, 25), (953, -32, 8), (1115, -323, -66)],
    [(310, -104, -5), (710, -240, -46), (850, -574, -105)],
    [(208, -172, -32), (435, -431, -69), (472, -680, -132)],
    [(66, -211, -47), (19, -445, -81), (39, -614, -119)],
]
# Tangents of the free edge. The inboard and outboard ends are pointed.
NOTCHES = [
    ((-129, 128, 4), (-1, 194, 6)),
    ((-84, 180, 6), (40, 150, 3)),
    ((-27, 160, 12), (60, 145, 12)),
    ((-79, 198, 12), (129, -240, 9)),
]
FAN = [(WRIST, *(WRIST + plane(*p) for p in row)) for row in CURVES]
TENDON = PchipInterpolator(
    [0, 0.25, 0.5, 0.625, 0.75, 0.938, 1],
    [
        WRIST,
        V(425, 332, -81),
        ELBOW,
        V(214, 298, -12),
        V(155, 282, -43),
        SHOULDER,
        V(33, 223, -115),
    ],
    axis=0,
)


def cubic(t, a, b, c, d):
    r = 1 - t
    return r**3 * a + 3 * t * r * r * b + 3 * t * t * r * c + t**3 * d


def rail(i, t):
    return cubic(t, *FAN[i]) if i < 4 else TENDON(t)


def bind(i, t):
    if i < 4:
        return mix(J[3], J[4 + i], smooth(0, 0.25, t))
    if t < 0.32:
        return mix(J[3], J[2], smooth(0.01, 0.17, t))
    if t < 0.71:
        return mix(J[2], J[1], smooth(0.35, 0.59, t))
    # Shoulder is already anchored to the chest at SHOULDER. A strong torso
    # blend across the inboard bay would invert its pleat on the downstroke.
    return mix(J[1], J[0], 0.018 * smooth(0.78, 1, t))


@lru_cache(None)
def loop(k):
    return np.roll(ring(k), k // 2, axis=0).T


def shaft(path, radii, tones, weights, sides=7, span=N):
    """Solid tapered shell. Bind entire rings together to retain shaft width."""
    d = unit(np.gradient(path, axis=0))
    u = unit(span - d * (d @ span)[:, None])
    v = np.cross(d, u)
    a, b = loop(sides)
    # Lighter keratin ridges on top, weathered joints.
    rings = [
        p + np.outer(a * w, x) + np.outer(b * h, y) for p, (w, h), x, y in zip(path, radii, u, v)
    ]
    tint = np.array([rgb(c) for c in tones])[:, None, :]
    tint = tint * (0.93 + 0.1 * a + 0.06 * b)[None, :, None]
    soup = shell(rings, np.clip(tint, 0, 1))
    vertices = np.vstack([np.vstack(rings), path[0], path[-1]])
    w = np.vstack([np.repeat(weights, sides, axis=0), weights[0], weights[-1]])
    return soup, vertices, w


def finger(i):
    scale = [1.0, 0.72, 0.68, 0.62][i]
    radius = (
        np.interp(
            T,
            [0, 0.12, 0.26, 0.31, 0.348, 0.46, 0.54, 0.57, 0.62, 0.82, 0.86, 0.93, 1],
            [24, 17, 14, 16, 14, 12, 11, 13, 10, 7, 8, 5.5, 2.5],
        )
        * scale
    )
    colors = [
        ("39312f", "433936", "52473f", "534840")[i] if k % 9 else "696052" for k in range(len(T))
    ]
    return shaft(
        [rail(i, t) for t in T],
        np.column_stack([radius * 0.78, radius]),
        colors,
        [bind(i, t) for t in T],
        10,
    )


def barb(i):
    tangent = unit(rail(i, 1) - rail(i, 0.964))
    base = rail(i, 1)
    t = np.linspace(0, 1, 9)
    verts = base + (t[:, None] * 42 - 13) * tangent - (t[:, None] ** 2) * 26 * Y
    r = np.interp(t, [0, 0.28, 0.59, 1], [6, 8, 5, 0.35])
    return shaft(
        verts,
        [(v, v) for v in r],
        ["40332c", "48392e", "554434", "615040", "75654e", "80694e", "896f52", "846744", "694f38"],
        [J[4 + i]] * len(t),
        9,
    )


def bone():
    r = np.interp(
        T, [0, 0.13, 0.26, 0.39, 0.5, 0.59, 0.77, 0.88, 1], [26, 22, 23, 25, 29, 27, 40, 41, 27]
    )
    c = ["564e47" if k % 5 else "49413e" for k in range(len(T))]
    return shaft(
        [rail(4, t) for t in T], np.column_stack((r * 0.9, r)), c, [bind(4, t) for t in T], 18, N
    )


def trailing_tendon():
    pos = [
        rail(4, t) + Z * a
        for t, a in zip(T, np.interp(T, [0, 0.33, 0.5, 0.79, 1], [0, 21, 19, 34, 26]))
    ]
    radius = np.interp(T, [0, 0.27, 0.5, 0.79, 1], [11, 13, 14, 22, 12])
    return shaft(pos, [(r, r) for r in radius], ["413937"] * len(T), [bind(4, t) for t in T], 9, N)


def thumb():
    pts = [
        (-7, 6, 0),
        (-10, 10, 4),
        (-13, 15, 9),
        (-17, 24, 16),
        (-19, 34, 18),
        (-20, 42, 14),
        (-19, 50, 3),
        (-17, 55, -14),
    ]
    rs = [9, 12, 11.7, 10.6, 8.6, 6.1, 3.6, 0.55]
    cs = ["493f31", "51453d", "625447", "85735d", "aa9377", "bda680", "c6ac84", "9b7f58"]
    return shaft(
        [WRIST + plane(*p) * 1.42 for p in pts],
        [(r * 1.4, r * 1.35) for r in rs],
        cs,
        [J[3]] * len(pts),
        10,
        X,
    )


def carpal():
    return shaft(
        [WRIST + plane(t, 0.24 * t, 0) for t in (-35, -25, -14, 12, 28, 41)],
        [(18, 20), (23, 30), (28, 34), (28, 39), (23, 31), (14, 16)],
        ["49413d", "61584d", "4e4339", "5c534b", "48413c", "39322d"],
        [J[3]] * 6,
        12,
    )


def veins(panel, t):
    """(position, strength) of a main trunk and its two capillaries."""
    k = [1, -0.82, 0.79, -0.54][panel]
    mid = 0.5 + k * (0.103 * sin(6 * t - 0.8) + 0.032 * cos(8 * t))
    # Two forks, one just inside half span and one near the scallop.
    lead = mid + 0.046 + 0.201 * smooth(0.42, 0.93, t)
    follow = mid - 0.046 - 0.17 * smooth(0.62, 0.96, t)
    power = np.interp(t, [0.17, 0.35, 0.77, 0.965, 1], [0.035, 0.51, 0.98, 0.14, 0])
    return [
        (follow, 0.76 * power * smooth(0.47, 0.62, t)),
        (mid, power),
        (lead, 0.73 * power * smooth(0.27, 0.43, t)),
    ]


def samples(panel, t):
    # Extra rows of vertices along each capillary, with a mildly raised ridge.
    if t == 0:
        return [(0, 0)]
    if t < 0.17:
        return [(a, 0) for a in (0, 0.2, 0.5, 0.8, 1.0)]
    marks = veins(panel, t)
    points = [(0, 0), (0.071, 0)]
    for i, (a, b) in enumerate(marks):
        r = 0.012 + 0.009 * (1 - t)
        gap = a - points[-1][0]
        if t >= 0.85 and gap > 0.127:
            points.append((a - gap * 0.5, 0))
        points.extend([(a - r, 0.48 * b if i > 0 and gap < 0.038 else 0), (a, b), (a + r, 0)])
    if t >= 0.85 and 0.93 - points[-1][0] > 0.127:
        points.append(((0.93 + points[-1][0]) * 0.5, 0))
    points.extend([(0.93, 0), (1, 0)])
    return points


def section(i, t, s, vein):
    p, q = rail(i, t), rail(i + 1, t)
    a, b = rail(i, 1), rail(i + 1, 1)
    da, db = NOTCHES[i]
    edge = cubic(s, a, a + plane(*da), b + plane(*db), b)
    arch = 4 * s * (1 - s)
    # Billow between the bones. Keep thin pointed tips free of the dark struts.
    camber = arch * sin(t * pi) * [31.0, 32.0, 28.0, 24.0][i] + arch * t * (
        1.7 * sin(31 * s + 2 * t) + 2.3 * cos(21 * s + 4 * t)
    )
    pos = (
        mix(p, q, s)
        + (edge - mix(a, b, s)) * t ** [2.6, 2.0, 2.0, 2.2][i]
        + (camber + 0.91 * vein) * N
    )
    blend = s * 0.63 + 0.37 * smooth(0.02, 0.98, s)
    if i == 3:
        blend = 1 - (1 - blend) ** (1 + 0.52 * smooth(0.4, 0.69, t))
    w = mix(bind(i, t), bind(i + 1, t), blend)
    warm = smooth(0.03, 0.61, t)
    light = smooth(0.31, 0.89, t) * smooth(0, 0.75, arch)
    color = mix(rgb("4b3630"), rgb("895340"), warm)
    color = mix(color, rgb("ba7850"), light)
    color *= (0.60 + 0.40 * smooth(0, 0.67, arch)) * (1 - 0.28 * vein)
    color *= 1 + 0.025 * sin(11 * s + 7 * t) + 0.014 * cos(53 * s + 9 * t)
    color = mix(color, rgb("4a3330"), 0.79 * smooth(0.89, 1.0, t))
    return pos, w, np.clip(color, 0, 1)


def membrane():
    v, w, c, f = [], [], [], []
    seams = {}
    for i in range(4):
        prev = []
        for row, t in enumerate(T):
            r = []
            for s, k in samples(i, t):
                key = ("wrist", 0) if row == 0 else (i + s, row)
                if key not in seams:
                    a, b, d = section(i, t, s, k)
                    seams[key] = len(v)
                    v.append(a)
                    w.append(b)
                    c.append(d)
                r.append((s, seams[key]))
            # Zipper consecutive rows from the leading edge toward the body.
            if prev:
                a = b = 0
                while a + 1 < len(prev) or b + 1 < len(r):
                    p = prev[a][1]
                    q = r[b][1]
                    # Preserve vein strips even as each branch bends across the sail.
                    advance = False
                    if a + 1 < len(prev) and b + 1 < len(r):
                        # Join the closest endpoints of unequal-width rows.
                        advance = abs(prev[a + 1][0] - r[b][0]) < abs(r[b + 1][0] - prev[a][0])
                    if len(prev) == len(r):
                        advance = a < b
                    if b + 1 == len(r) or a + 1 < len(prev) and advance:
                        a += 1
                        f.append((p, q, prev[a][1]))
                    else:
                        b += 1
                        f.append((p, q, r[b][1]))
            prev = r
    return surface(v, np.asarray(f)[:, ::-1], c), np.array(v), np.array(w)


@lru_cache(None)
def _kit():
    parts = {f"ray{i}": finger(i) for i in range(4)}
    parts.update({f"barb{i}": barb(i) for i in range(4)})
    parts.update(
        ray4=trailing_tendon(), sail=membrane(), arm=bone(), knuckles=carpal(), hook=thumb()
    )
    return {k: (t, cKDTree(p), w) for k, (t, p, w) in parts.items()}


def wing():
    """BlockN/FlockN triangle streams: XYZ mm, normals and sRGB per corner."""
    return {k: t.copy() for k, (t, _, _) in _kit().items()}


def weights(name, points):
    """Retrieve authored joint rows in JOINTS order at bind vertices on either side."""
    _, tree, w = _kit()[name]
    xyz = np.asarray(points, dtype=float).copy()
    xyz[:, 0] = abs(xyz[:, 0])
    _, ix = tree.query(xyz, workers=1)
    return w[ix]
