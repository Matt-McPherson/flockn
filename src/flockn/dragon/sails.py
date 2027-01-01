"""Emberling's right patagium. Millimetres, +X right, +Y up, -Z rostral.

The fan shares actual rail vertices across panels. Branching capillaries are
sculpted into the fan's cross-sections, not floating decals. Each joint weight
on a boundary is copied from the corresponding spar, including the inner arm.
"""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from flockn.anatomy import mix, rgb, ring, shell, smooth, surface, unit

from .body import ELBOW, SHOULDER, WRIST, V, Y, Z

SEED = 1739
JOINTS = ("body", "shoulder", "elbow", "wrist", "ray0", "ray1", "ray2", "ray3")
MATERIALS = {
    "sail": "apricot web, double-sided",
    "hook": "ivory",
    "ray": "teal spars",
    "arm": "jade",
    "knuckles": "jade",
}
# Spread the fingers outboard and aft in the XZ plane; Y only contributes
# a little dihedral and the soft camber between each pair of fingers.
U = unit(V(0.968, 0.018, 0.25))
FORWARD = unit(np.cross(Y, U))
N = np.cross(U, FORWARD)
T = np.array([0.0, 0.09, 0.175, 0.27, 0.37, 0.47, 0.57, 0.67, 0.765, 0.85, 0.915, 0.965, 1.0])
J = np.eye(len(JOINTS))


def plane(span, chord, relief):
    return span * U + chord * FORWARD + 0.37 * relief * N


# The four phalanges open around a common carpal pivot. Triples in fan space.
CURVES = [
    [(167, 49, 11), (409, 54, 9), (502, -62, -6)],
    [(143, 1, -11), (329, -39, -16), (350, -177, -30)],
    [(88, -42, -23), (193, -113, -49), (194, -237, -56)],
    [(27, -66, -32), (77, -150, -54), (61, -246, -67)],
]
# Tangents of the free edge. The inboard and outboard ends are pointed.
NOTCHES = [
    ((-82, 62, -7), (-5, 104, -3)),
    ((-50, 77, 3), (9, 99, 1)),
    ((-17, 78, 4), (20, 64, 6)),
    ((-40, 65, 2), (85, -2, -7)),
]
FAN = [(WRIST, *(WRIST + plane(*p) for p in row)) for row in CURVES]
TENDON = PchipInterpolator(
    [0, 0.27, 0.47, 0.57, 0.765, 0.915, 1],
    [
        WRIST,
        V(210, 235, -130),
        ELBOW,
        V(137, 226, -100),
        V(88, 216, -96),
        SHOULDER,
        V(33, 187, -87),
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
    """Order the profile from the underside, keeping the painted highlight on top."""
    return np.roll(ring(k), k // 2, axis=0).T


def shaft(path, radii, tones, weights, sides=7, span=N):
    """Solid tapered shell. Bind entire rings together to retain shaft width."""
    d = unit(np.gradient(path, axis=0))
    u = unit(span - d * (d @ span)[:, None])
    v = np.cross(d, u)
    a, b = loop(sides)
    # Paint a narrow sea-glass side light on the teal struts.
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
    scale = [1.0, 0.83, 0.73, 0.35][i]
    radius = np.array([12, 10.7, 9.2, 8.6, 8, 7.7, 7.2, 6.6, 5.7, 4.3, 3.15, 1.85, 0.48]) * scale
    rgb0 = [
        "183b40",
        "18373b",
        "214448",
        "2a5253",
        "315d56",
        "285352",
        "244a4c",
        "244948",
        "1f4143",
        "203f3e",
        "2d4139",
        "63331c",
        "ab441d",
    ]
    rgb1 = [
        "152c31",
        "1c3135",
        "1a3233",
        "1d3838",
        "23403e",
        "203938",
        "223b3b",
        "1f3434",
        "243634",
        "293532",
        "433420",
        "753313",
        "ca551d",
    ]
    rgb2 = [
        "4d281a",
        "773219",
        "974019",
        "bb4b17",
        "cc5217",
        "e45c19",
        "e45b1c",
        "eb641d",
        "f1771e",
        "ff9526",
        "f99121",
        "f8922a",
        "d45c16",
    ]
    return shaft(
        [rail(i, t) for t in T],
        np.column_stack([radius * 0.78, radius]),
        [rgb0, rgb1, rgb1, rgb2][i],
        [bind(i, t) for t in T],
        7,
    )


def bone():
    r = np.array([13.5, 14, 13.6, 13.9, 14.5, 17.9, 16.4, 17.6, 19.8, 24, 26.5, 23, 15])
    c = [
        "193438",
        "1b3f42",
        "204e4f",
        "295c57",
        "285550",
        "254d4e",
        "1d424a",
        "245556",
        "2b615e",
        "305e56",
        "265253",
        "14393f",
        "173c45",
    ]
    return shaft(
        [rail(4, t) for t in T], np.column_stack((r * 0.9, r)), c, [bind(4, t) for t in T], 10, N
    )


def trailing_tendon():
    # Narrow indigo rear ridge, tucked through the upper arm and into the flank.
    pos = [rail(4, t) + Z * a for t, a in zip(T, [0, 5, 7, 8, 8, 10, 11, 13, 16, 18, 23, 18, 10])]
    radius = [6, 8, 8, 8, 7, 9, 9, 8, 7, 7, 6, 5, 2]
    return shaft(pos, [(r, r) for r in radius], ["13383b"] * len(T), [bind(4, t) for t in T], 6, N)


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
    cs = ["926740", "c79259", "ffd190", "ffe3a3", "ffe8b5", "ffe2a6", "ffd498", "bd8349"]
    return shaft(
        [WRIST + plane(*p) for p in pts], [(r * 1.1, r) for r in rs], cs, [J[3]] * len(pts), 8
    )


def carpal():
    return shaft(
        [WRIST + plane(t, 0.25 * t, 0) for t in (-17, -13, -7, 6, 14, 19)],
        [(9, 10), (13, 16), (16, 18), (16, 19), (13, 17), (10, 10)],
        ["213d3d", "16363b", "24484c", "285355", "173d40", "152e34"],
        [J[3]] * 6,
        9,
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
    camber = arch * sin(t * pi) * [13.0, 10.0, 8.0, 5.0][i]
    pos = (
        mix(p, q, s)
        + (edge - mix(a, b, s)) * t ** [2.6, 2.0, 2.0, 1.7][i]
        + (camber + 0.38 * vein) * N
    )
    blend = s * 0.63 + 0.37 * smooth(0.02, 0.98, s)
    if i == 3:
        blend = 1 - (1 - blend) ** (1 + 0.52 * smooth(0.4, 0.69, t))
    w = mix(bind(i, t), bind(i + 1, t), blend)
    warm = smooth(0.03, 0.61, t)
    light = smooth(0.31, 0.89, t) * smooth(0, 0.75, arch)
    # A blood-orange base, gold near the rim. Keep the ribs backlit and dark.
    color = mix(rgb("7c321d"), rgb("ff7c23"), warm)
    color = mix(color, rgb("ffcc54"), light)
    color *= (0.69 + 0.31 * smooth(0, 0.53, arch)) * (1 - 0.142 * vein)
    color *= 1 + 0.025 * sin(11 * s + 7 * t) + 0.014 * cos(53 * s + 9 * t)
    color = mix(color, rgb("d65118"), 0.82 * smooth(0.965, 1.0, t))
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
