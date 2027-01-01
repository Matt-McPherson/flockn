"""Amazon parrot body. Rest-space millimetres, +Y up, -Z forward, sRGB."""

from math import cos, pi, radians, sin, tau
from random import Random

import numpy as np

from . import anatomy as art
from . import seabirds as gull
from . import solids
from .anatomy import join, mirror, mix, pair, rgb, smooth, unit

X, Y, Z = gull.X, gull.Y, gull.Z
PIVOTS = {
    "body": (0, 170, -15),
    "neck": (0, 229, -32),
    "head": (0, 263, -50),
    "jaw": (0, 319, -115),
    "leg.L": (-38, 75, 21),
    "leg.R": (38, 75, 21),
    "foot.L": (-38, 13, 4),
    "foot.R": (38, 13, 4),
}
# rump shade, mantle, flank, breast, gorget, cheek shadow, cheek, cheek light,
# poll, cap, frontlet shadow, scarlet, crest tips.
SWATCHES = {
    "green": (
        "254b17",
        "397825",
        "619921",
        "91b61e",
        "c3db35",
        "eb9907",
        "ffcc06",
        "ffe439",
        "167976",
        "416db3",
        "9b110f",
        "ed2616",
        "ff5730",
    ),
    "scarlet": (
        "640b21",
        "930f20",
        "be1424",
        "dc1a1a",
        "f82e1c",
        "d69662",
        "ffdfad",
        "fff1d9",
        "b92524",
        "e4382c",
        "d9320b",
        "ff6413",
        "ffab30",
    ),
    "teal": (
        "07444a",
        "08706b",
        "0d9181",
        "1ea393",
        "51c4af",
        "509abc",
        "8bd7ed",
        "cbf6ff",
        "246fa1",
        "485ba3",
        "9d1123",
        "e92922",
        "ff592b",
    ),
    "gold": (
        "82500d",
        "be8710",
        "eca816",
        "ffc922",
        "ffe046",
        "e39636",
        "ffdc86",
        "fff2ca",
        "df9f14",
        "ffcf32",
        "cd2c08",
        "ff5114",
        "ff9123",
    ),
}


# Reverse the keel stations, lift the tail socket and shorten the
# afterbody. z: original gull section, y & c: new waterline and fore/aft
# centre; the two factors shape the lateral and vertical donor radii.
def _torso():
    keel = []
    for z, y, c, fw, fd in [
        (226, 45, 50, 0.76, 1.34),
        (178, 52, 43, 0.85, 1.04),
        (147, 65, 37, 0.97, 1.16),
        (125, 83, 30, 1.02, 1.16),
        (85, 103, 21, 0.98, 1.08),
        (62, 124, 11, 0.98, 1.08),
        (23, 148, -2, 0.98, 1.03),
        (0, 174, -15, 0.96, 1.0),
        (-39, 197, -22, 0.97, 0.98),
        (-65, 216, -27, 0.96, 0.94),
        (-99, 234, -31, 0.96, 0.95),
        (-110, 249, -35, 0.91, 0.88),
        (-135, 267, -39, 0.96, 0.91),
        (-144, 280, -42, 0.93, 0.80),
        (-163, 295, -45, 0.96, 0.83),
        (-168, 303, -45, 0.97, 0.87),
    ]:
        _, w, d = gull._sample(gull.GULL_KEEL, z)
        keel.append((y, c, w * fw, d * fd))
    return np.array(keel)


BODY = _torso()
# Generous nested sockets under both ends of the moving collar.
NECK = np.array(
    [
        (196, -24, 45, 58),
        (209, -25, 66, 74),
        (226, -29, 74, 83),
        (241, -34, 72, 81),
        (257, -39, 66, 74),
        (274, -45, 62, 69),
        (288, -49, 58, 64),
        (303, -51, 53, 58),
        (319, -52, 40, 47),
        (329, -52, 23, 27),
        (332, -52, 9, 13),
    ],
    float,
)


# Gull chart: increasing y, azimuth from the breast towards the right wing.
def _at(table, y, a):
    c, w, d = gull._sample(table, y)
    p = np.array([w * sin(a), y, c - d * cos(a)])
    dc, dw, dd = (gull._sample(table, y + 2.0) - gull._sample(table, y - 2.0)) / 4.0
    n = unit(np.cross([dw * sin(a), 1, dc - dd * cos(a)], [w * cos(a), 0, d * sin(a)]))
    return p, n


def _skin(table, tone, n=24):
    rings, cols = [], []
    for y, c, w, d in table:
        # +X by -Z = +Y, winding shared with BlockN's +Y cylinder.
        uv = art.ring(n)
        rings.append(np.column_stack([w * uv[:, 0], np.full(n, y), c - d * uv[:, 1]]))
        cols.append([tone(y, q) for q in uv[:, 1]])
    return art.shell(rings, cols)


# Adapt the donor _feather geometry to smooth, two-web contour feathers.
# Same local frame (normal, longitudinal tangent, skewed rachis), but the
# entire lenticular section gets its own interpolated vertex tint and normal.
# Vertices are shared within one closed vane only, never across vanes.
_VANE_FACES = (
    [(0, 1 + (i + 1) % 6, 1 + i) for i in range(6)]
    + art.bridge(1, 7, 6)
    + art.bridge(7, 13, 6)
    + [(13 + i, 13 + (i + 1) % 6, 19) for i in range(6)]
)


def _vane(R, curve, width, depth, tone, sharp=False):
    """curve(t) supplies (centreline, out). width is the full chord."""
    ts = (0, 0.32, 0.62, 0.865, 1.0)
    path, out = (np.array(v) for v in zip(*(curve(t) for t in ts)))
    tangent = unit(np.gradient(path, axis=0))
    across = unit(np.cross(out, tangent))
    normal = np.cross(tangent, across)
    lean, shift = R.uniform(-0.17, 0.17), R.uniform(-0.07, 0.07)
    s = np.array([-1, 0, 1, 0.71, lean, -0.71])
    h = np.array([0, -0.81, 0, 0.67, 1, 0.71])
    ws = np.array([0.94, 0.88, 0.47] if sharp else [0.84, 1, 0.73]) * (0.5 * width)
    ds = np.array([0.91, 1.0, 0.66]) * depth
    b, n, along = (p[1:-1, None, :] for p in (across, normal, tangent))
    x = (ws[:, None] * s)[..., None]
    y = (ds[:, None] * h)[..., None]
    r = path[1:-1, None, :] + x * b + y * n
    # Soft bevel at each lip, a little camber at the shoulders.
    nn = (
        np.array([-0.94, 0, 0.94, 0.37, 0.04, -0.41])[None, :, None] * b
        + np.array([0.28, -1, 0.28, 0.95, 1, 0.92])[None, :, None] * n
        + np.array([-0.14, 0.04, 0.23])[:, None, None] * along
    )
    pts = np.vstack([path[0], r.reshape(-1, 3), path[-1]])
    norms = np.vstack([normal[0] - tangent[0], nn.reshape(-1, 3), normal[-1] + 0.56 * tangent[-1]])
    paint = np.asarray([tone(t) for t in ts]) if callable(tone) else np.broadcast_to(tone, (5, 3))
    # Root occlusion and fine midrib highlight are vertex colours. No lighting
    # direction is baked into the plumage; each web catches the key separately.
    paint = paint * np.array([0.58, 0.86, 1.0, 1.055, 0.98])[:, None] * (1 + shift)
    value = np.array([0.76, 0.61, 0.79, 0.94, 1.065, 1.0])
    web = paint[1:-1, None, :] * value[None, :, None]
    col = np.vstack([paint[0], web.reshape(-1, 3), paint[-1]])
    return art.surface(pts, _VANE_FACES, np.clip(col, 0.0, 1.0), norms)


def _chest(P, R, collar=False):
    table = NECK if collar else BODY

    def tone(y, q):
        front = smooth(-0.80, 0.92, q)
        mid = mix(P[0], P[1], smooth(47, 195, y))
        side = mix(mid, P[2], 0.9 * front)
        sunny = mix(P[3], P[4], smooth(161, 270, y))
        return mix(side, sunny, front**2 * smooth(69, 213, y))

    bits = [_skin(table, lambda y, q: tone(y, q) * 0.73, 28)]
    # collar tiers, extended all around the keel. Stagger the fans
    # and curl their tips back toward the train; longer, looser throat fringe.
    tiers = (
        [(254, 203, 29), (271, 224, 26), (285, 238, 24), (302, 254, 24), (316, 275, 22)]
        if collar
        else [
            (91, 49, 22),
            (109, 58, 25),
            (128, 72, 27),
            (147, 91, 30),
            (167, 109, 32),
            (184, 127, 33),
            (202, 148, 32),
            (220, 165, 31),
            (238, 185, 30),
            (254, 203, 28),
        ]
    )
    for j, (root, end, num) in enumerate(tiers):
        for i in range(num):
            a = tau * (i + 0.47 * (j % 2) + R.uniform(-0.13, 0.13)) / num
            twist = (0.17 if collar else 0.22) * sin(a) + R.uniform(-0.07, 0.07)
            y0 = root + R.uniform(-3.0, 3.0)
            y1 = end + R.uniform(-4.0, 4.0)
            _, w, d = gull._sample(table, 0.47 * y0 + 0.53 * y1)
            width = (w * cos(a) ** 2 + d * sin(a) ** 2) * tau / num * R.uniform(1.21, 1.57)
            rise = R.uniform(3.2, 4.5)

            def curve(t):
                p, n = _at(table, y0 + t * (y1 - y0), a + twist * t)
                lift = rise * (-0.78 + 2.26 * t + 0.31 * sin(t * pi))
                if collar:
                    lift += 2.9 * t
                return p + lift * n, n

            ink = tone(0.33 * y0 + 0.67 * y1, cos(a + 0.67 * twist))
            bits.append(_vane(R, curve, width, rise, ink, sharp=collar and j < 2))
    return join(bits)


# The head chart is radial around the face rather than around the neck:
# t = degrees away from the bill; a = roll from the sagittal plane. A
# flattened cheek and slightly aft poll soften the line into the nape.
_C = np.array([0.0, 320.0, -55.0])
_W = max(r[2] for r in gull.GULL_SKULL) * 1.35
_D = max(r[3] for r in gull.GULL_SKULL) * 1.33
_H = 74.0
_EYE = np.array([54.4, 346.0, -98.0])
_LOOK = unit([1.0, 0.17, -0.73])
_FORWARD = unit(np.cross(Y, _LOOK))
_UP = np.cross(_LOOK, _FORWARD)


def _face(t, a):
    t, a = radians(t), radians(a)
    x, y, z = sin(t) * sin(a), sin(t) * cos(a), -cos(t)
    p = _C + [_W * x * (1.0 - 0.069 * y), _H * y, _D * z + 3 * y]
    n = unit([x / _W, (y + 0.069 * x * x - 0.036 * z) / _H, z / _D])
    return p, n


def _skull(P):
    table = []
    for lat in range(-86, 87, 8):
        c, s = cos(radians(lat)), sin(radians(lat))
        table.append((_C[1] + _H * s, _C[2] + 3 * s, _W * c * (1.0 - 0.069 * s), _D * c))

    def tone(y, q):
        tint = mix(P[1], P[2], smooth(-0.65, 0.79, q))
        tint = mix(tint, P[6], smooth(0.15, 0.72, q) * smooth(276, 314, y) * smooth(345, 327, y))
        tint = mix(tint, P[8], smooth(360, 387, y))
        return 0.78 * mix(tint, P[10], smooth(0.59, 0.88, q) * smooth(319, 347, y))

    return _skin(table, tone, 32)


def _head(P, R):
    # Swept occipital plumes, from the lower nape back up to the poll. The
    # outermost tips are lifted farther off the skull to bridge the collar.
    bits = [_skull(P)]
    for j, (y0, y1) in enumerate([(309, 262), (326, 280), (341, 295), (357, 314), (371, 331)]):
        for i in range(-5, 6):
            a = pi + (i + 0.45 * (j % 2) + R.uniform(-0.15, 0.15)) * 0.185
            delta = R.uniform(-0.08, 0.08) + 0.10 * sin(a)
            drop = y0 - y1 + R.uniform(-4, 4)
            lift = R.uniform(6.0, 10.0)

            def nape(t):
                y = (y0 - drop * t - 320) / _H
                u = np.sqrt(1 - y * y)
                angle = a + t * delta
                x, z = u * sin(angle), -u * cos(angle)
                p = _C + [_W * x * (1.0 - 0.069 * y), _H * y, _D * z + 3 * y]
                n = unit([x, y, z])
                return p + n * (-4.0 + t * (lift + 4.0) + 2.0 * sin(pi * t)), n

            shade = mix(P[0], P[1], 0.50 + 0.1 * j)
            bits.append(_vane(R, nape, R.uniform(17, 22), 3.35, shade, True))
    rows = []
    for j, (t0, t1, count) in enumerate(
        [
            (119, 148, 11),
            (105, 139, 14),
            (91, 124, 16),
            (77, 110, 19),
            (63, 95, 20),
            (51, 81, 19),
            (39, 67, 17),
            (28, 52, 14),
            (16, 39, 11),
            (9, 29, 8),
        ]
    ):
        for i in range(count):
            a0 = (i + 0.22 + 0.53 * (j % 2) + R.uniform(-0.16, 0.16)) * 166 / count
            # Cheek feathers fan back *under* the orbit rather than drawing
            # a painted circle over the eye. Let the lowest row dip and turn.
            t = t0 + R.uniform(-2.0, 2.0)
            end = t1 + R.uniform(-2.0, 3.0)
            drift = (6 + 14 * smooth(125, 56, t0)) * sin(radians(a0))
            a1 = a0 + drift + R.uniform(-3, 3)
            if t0 >= 91:
                a1 += 4 * sin(radians(a0))
            if 38 <= a0 < 68 and t0 <= 51:
                a1 -= 18
            if t0 <= 28 and a0 > 119:  # deep inside the throat & lower bill
                continue
            width = 1.44 * (_W * pi * 166 / 180) * sin(radians((t + end) / 2)) / count
            width *= R.uniform(0.88, 1.11)
            radius = R.uniform(2.45, 3.2) * (0.78 if t0 <= 28 else 1.0)
            lift = R.uniform(4.9, 7.3) + (3 if t0 >= 91 else 0)

            # Project the down into an almond-shaped socket on both sides.
            # Distance is measured on the tangent plane, not in screen space.
            def curve(u):
                p, n = _face(t + (end - t) * u, a0 + (a1 - a0) * u)
                h = -0.95 * radius + (lift + 0.95 * radius) * u + 1.6 * sin(pi * u)
                diff = p - _EYE
                if diff @ _LOOK > -29:
                    d = np.hypot(diff @ _FORWARD * 0.87, diff @ _UP)
                    h = h - (h + 7) * smooth(23.0, 13.6, d)
                return p + h * n, n

            # The red frontlet is a short band, not a red skull. Cream,
            # yellow or ice auriculars flow aft under the eye, then give way
            # to a distinctly darker green/red/teal olive nape.
            def tone(u):
                f = 0.70 + 0.30 * u
                a = a0 + (a1 - a0) * f
                b = t + (end - t) * f
                tint = mix(P[1], P[2], smooth(122, 52, b))
                tint = mix(tint, P[3], 0.51 * smooth(77, 55, b) * smooth(99, 135, a))
                cap = mix(P[8], P[9], smooth(36, 19, a))
                tint = mix(tint, cap, smooth(55, 30, a) * smooth(44, 77, b) * smooth(157, 114, b))
                y = _face(b, a)[0][1]
                patch = smooth(279, 299, y) * smooth(349, 330, y) * smooth(104, 82, b)
                cheek = mix(P[5], P[6], smooth(284, 310, y))
                cheek = mix(cheek, P[7], 0.70 * smooth(307, 337, y))
                tint = mix(tint, cheek, patch)
                red = mix(P[10], P[11], smooth(323, 365, y))
                red = mix(red, P[12], 0.60 * smooth(353, 376, y))
                mask = smooth(62, 46, b) * smooth(319, 342, y)
                return mix(tint, red, mask)

            rows.append(_vane(R, curve, width, radius, tone, sharp=t0 <= 28 or a0 < 35))
    bits.append(pair(join(rows)))
    # Narrow crimson lancets grow from the cere. Keep the thin comb higher
    # than the first tier of blue/teal feathers to make the silhouette read.
    for i in range(-6, 7):
        a0 = 10.2 * i
        a1 = 8.3 * i + R.uniform(-2, 2)
        b1 = 52.0 - 0.19 * i * i + R.uniform(-2, 2)

        def comb(t):
            p, n = _face(15 + t * (b1 - 15), a0 + t * (a1 - a0))
            return p + n * (-1.0 + 9.0 * t + 2.1 * sin(pi * t)), n

        def crimson(t):
            hot = mix(P[11], P[12], 0.74 * smooth(0.33, 1, t))
            return mix(P[10], hot, smooth(0.09, 0.80, t) * (1 - 0.014 * i * i))

        bits.append(_vane(R, comb, 11.0, 2.45, crimson, sharp=True))
    return join(bits)


def _polar(o, axis, profile, n, colour=None):
    """Closed lathe along a sight line. Profile may turn back into a socket."""
    u = unit(np.cross(Y, axis))
    v = np.cross(axis, u)
    x, y = art.ring(n).T
    dirs = np.outer(x, u) + np.outer(y, v)
    steps, cols = [], []
    for r, h, tone in profile:
        steps.append(o + axis * h + dirs * r)
        if colour is not None:
            cols.append(colour(x, y, r, h, rgb(tone)))
        else:
            cols.append(np.broadcast_to(rgb(tone), dirs.shape))
    return art.shell(steps, cols)


def _eyes():
    # Gull orbital profile re-cut with a round cornea, amber starburst iris,
    # wide dark pupil and shade beneath the upper lid. Small catchlights are
    # convex geometry; the moving highlight is supplied by the eye material.
    def iris(x, y, r, h, c):
        theta = np.arctan2(y, x)
        sun = 0.925 + 0.115 * np.sin(11 * theta + 0.2) + 0.059 * np.sin(17 * theta)
        v = sun if 7.3 <= r < 10.5 else np.ones_like(y)
        v *= 1.0 - 0.46 * smooth(0.1, 1.0, y * r / 10.0)
        tint = np.outer(v, c)
        if r < 7.3:
            tint = mix(tint, rgb("455270"), 0.45 * smooth(0.4, 4.0, r * y))
        return np.clip(tint, 0.0, 1.0)

    globe = _polar(
        _EYE,
        _LOOK,
        [
            (5, -7, "2f1d17"),
            (11, -5, "251613"),
            (12.5, -1, "1d1011"),
            (11.9, 0.65, "120d11"),
            (10.9, 1.66, "1b1110"),
            (10.32, 2.19, "643316"),
            (9.76, 2.75, "f8b733"),
            (8.82, 3.49, "d8851b"),
            (7.50, 4.29, "884308"),
            (7.19, 4.47, "100a0a"),
            (6.75, 4.71, "07070b"),
            (4.3, 5.64, "13141a"),
            (2.18, 6.04, "0a0d12"),
            (0.82, 6.14, "101319"),
        ],
        32,
        iris,
    )
    wet = [globe]
    for a, b, r, c in [(3.15, 3.76, 1.32, "fffaf1"), (-2.67, 4.21, 0.53, "bdcce0")]:
        offset = a * _FORWARD + b * _UP
        p = _EYE + 5.38 * _LOOK + offset
        axis = unit(_LOOK + offset * 0.069)
        wet.append(
            _polar(
                p,
                axis,
                [(0.75 * r, -0.66, c), (r, 0.03, c), (0.62 * r, 0.21, c), (0.22 * r, 0.26, c)],
                9,
            )
        )

    # Raised parchment lids. The temporal edge pinches back to follow the
    # canthus, with two concentric creases interrupting the fleshy surround.
    rings, inks = [], []
    x, y = art.ring(32).T
    for r, h, col in [
        (7, -9, "653f2e"),
        (16, -8, "603321"),
        (21.6, -6.9, "985633"),
        (20, -3.2, "c8875c"),
        (18.2, -1.9, "f4d1a5"),
        (17.4, -2.1, "c08a5e"),
        (16.7, -0.93, "ffdeb8"),
        (15.4, -0.32, "e8b783"),
        (14.6, -0.68, "a46c47"),
        (13.7, 0.54, "f7cf9e"),
        (12.8, 1.28, "e8b381"),
        (12.1, 1.23, "885138"),
        (11.55, 1.1, "40211d"),
        (10.5, -0.7, "211413"),
        (7, -4, "3d251f"),
    ]:
        radial = smooth(12.0, 20.0, r)
        width = r * x * (1.0 + radial * 0.055)
        height = r * y * (0.91 - radial * 0.15 * x * x) + radial * 0.7 * (-x)
        crease = 0.22 * np.sin(np.arctan2(y, x) * 13 + 0.27) * radial
        lift = h + crease + 0.57 * y - 2.0 * radial * np.maximum(0.0, -x) ** 3
        rings.append(
            _EYE + np.outer(width, _FORWARD) + np.outer(height, _UP) + np.outer(lift, _LOOK)
        )
        inks.append(
            np.outer(0.87 - 0.24 * smooth(0.25, 1.0, y), mix(rgb(col), rgb("b28f6c"), radial * 0.6))
        )
    return pair(join(wet)), pair(art.shell(rings, inks))


# A section of each mandible gives outer (y,z), inner (y,z), half breadth,
# tone. Instead of a straight gull culmen the outer wall curls well past the
# closing edge. The last four stations are *below* the lower mandible.
_CULMEN = [
    (339, -105, 318, -106, 32, "774533"),
    (348, -118, 323, -117, 36, "b28668"),
    (353, -131, 322, -127, 35.5, "f3cf9f"),
    (352, -140, 320, -133, 34, "ddba96"),
    (348, -151, 314, -139, 31.5, "ae8b70"),
    (341, -163, 306, -144, 28, "786055"),
    (332, -172, 301, -149, 24, "504642"),
    (322, -177, 301, -154, 19, "433b3c"),
    (311, -179, 302, -158, 15, "373338"),
    (300, -178, 299, -161, 11, "302e33"),
    (290, -175, 293, -162, 8, "28272e"),
    (282, -170, 285, -161, 5, "25252b"),
    (276, -164, 278, -159, 2.4, "201e23"),
    (273, -159, 273.5, -158, 0.56, "1b191e"),
]
_LOWER = [
    (319, -103, 286, -104, 28, "493430"),
    (321, -117, 281, -116, 33, "3e3030"),
    (318, -129, 281, -129, 32, "383033"),
    (312, -137, 283, -140, 29, "3c3534"),
    (304, -143, 286, -149, 26, "45403d"),
    (299, -149, 290, -155, 21, "413d39"),
    (299, -154, 294, -158, 16, "353336"),
    (300, -157, 298, -159, 9, "2a282c"),
    (300, -158, 299.6, -158.6, 2, "1c191b"),
]


def _mandible(jaw=False):
    # Clockwise as seen from the tail. Each side has a rounded cutting lip
    # and rolls into a dark mouth interior. Graduated longitudinal striae
    # follow the curvature (not separate shells on top of the bill).
    if not jaw:
        section = [
            (0, 0, 1.0),
            (0.22, 0.017, 1.08),
            (0.32, 0.034, 0.97),
            (0.42, 0.052, 1.04),
            (0.62, 0.122, 1.0),
            (0.76, 0.207, 0.93),
            (0.86, 0.297, 0.94),
            (0.932, 0.41, 0.9),
            (0.983, 0.56, 0.78),
            (1, 0.72, 0.68),
            (0.983, 0.854, 0.66),
            (0.93, 0.965, 0.65),
            (0.873, 1.0, 0.84),
            (0.80, 1.0, 0.32),
            (0.68, 0.96, 0.26),
            (0, 0.93, 0.20),
        ]
    else:
        section = [
            (0, 0, 0.39),
            (0.68, 0, 0.41),
            (0.82, 0.02, 0.35),
            (0.92, 0.05, 0.58),
            (0.97, 0.10, 0.99),
            (1, 0.25, 1.0),
            (0.94, 0.48, 0.90),
            (0.82, 0.67, 1.0),
            (0.63, 0.83, 1.08),
            (0.40, 0.94, 1.0),
            (0, 1.0, 0.94),
        ]
    outline = section + [(-x, f, k) for x, f, k in section[-2:0:-1]]
    rows, paint = [], []
    for y, z, y1, z1, w, col in _LOWER if jaw else _CULMEN:
        rows.append([[w * x, y + f * (y1 - y), z + f * (z1 - z)] for x, f, k in outline])
        colors = []
        for x, f, k in outline:
            pigment = rgb(col)
            if not jaw:
                pigment = mix(pigment, rgb("383234"), 0.86 * smooth(0.19, 0.90, f))
            colors.append(np.minimum(1.0, pigment * k))
        paint.append(colors)
    return art.shell(rows, paint)


def _bill():
    # A sculpted waxy cere with a rolled edge folding into an inset nostril.
    # The dark recess is part of this single solid, not an eye-like decal.
    o = np.array([16.0, 349.0, -141.5])
    axis = unit([0.50, 0.71, -0.59])
    cere = _polar(
        o,
        axis,
        [
            (5.0, -11.0, "975e41"),
            (13.0, -7.0, "a96e51"),
            (14.5, -3.4, "cc976e"),
            (12.0, -0.85, "edc69e"),
            (9.0, 1.1, "e2ab81"),
            (7.2, 2.95, "e6b38d"),
            (5.8, 4.05, "ffdab3"),
            (4.82, 4.13, "f5c9a5"),
            (4.06, 3.64, "ae7455"),
            (3.68, 2.50, "613829"),
            (3.23, 1.28, "331b18"),
            (1.26, 0.68, "251417"),
        ],
        20,
    )
    return join([_mandible(), pair(cere)]), _mandible(True)


def _leg(P, R):
    # Start inside the flank. Reuse the gull's collar to draw the short fringe.
    thigh = [
        (22, 7, 7, 9),
        (27, 8, 14, 14),
        (36, 9, 20, 20),
        (49, 14, 24, 25),
        (66, 18, 27, 30),
        (84, 22, 26, 31),
        (99, 26, 22, 24),
        (110, 30, 12, 13),
    ]
    stock = _skin(thigh, lambda y, q: mix(P[0], P[2], 0.46 + 0.28 * q) * 0.76, 14)
    with solids.batch() as pieces:
        gull._collar(
            R,
            thigh,
            [
                (48, 19, pi, 11, 0.29, 3.2, ["ivory"]),
                (60, 28, pi, 12, 0.22, 3.3, ["ivory"]),
                (76, 39, pi, 14, 0.24, 3.7, ["ivory"]),
                (90, 53, pi, 14, 0.18, 3.9, ["ivory"]),
            ],
        )
        fringe = pieces[gull.MAT["ivory"]]
    bits = [stock]
    for vane in fringe:
        pts, ix = np.unique(vane.reshape(-1, 3), axis=0, return_inverse=True)
        c = mix(P[1], P[2], smooth(31, -12, np.mean(pts[:, 2])))
        shade = 0.69 + 0.38 * smooth(max(pts[:, 1]), min(pts[:, 1]), pts[:, 1])
        bits.append(art.surface(pts, ix.reshape(-1, 3), np.outer(shade, c)))
    plumage = join(bits)
    plumage[:, :, 0] += 38
    shin = art.tube(
        [
            ([38, y, z], w, w, c)
            for y, z, w, c in [
                (6, 3, 7, "433942"),
                (11, 4, 10, "796d79"),
                (17, 5, 9, "8e8290"),
                (20, 6, 8.5, "706873"),
                (22, 6, 9, "877c89"),
                (27, 7, 9, "514b54"),
                (32, 9, 10, "58505a"),
                (38, 10, 8, "5e5660"),
            ]
        ],
        X,
        12,
    )
    return join([plumage, shin])


def _digit(front, outer):
    # Around an X-axis branch: y = -24 + r cos(u), z = +/- r sin(u).
    # Opposing pairs pass under the centre line with the rear claws slightly
    # shorter. Segment ends compress at the pads and flare on the knuckles.
    side = 1 if outer else -1
    zdir = -1 if front else 1
    sweep = (98 if outer else 88) if front else (75 if outer else 83)
    count = 8 if front else 7

    def point(t, r):
        angle = radians(-7.0 + t * (sweep + 7))
        x = 38 + side * (4.0 + (5.7 if front else 8.0) * smooth(0.0, 1.0, t))
        return np.array([x, -24 + r * cos(angle), zdir * r * sin(angle)])

    steps = []
    for i in range(count):
        for u, h, c in [(0, 0.90, "554c5a"), (0.23, 1.0, "8c8290"), (0.77, 1.03, "a196a0")]:
            t = (i + u) / count
            r = 7.1 - 0.95 * t + 0.43 * cos(5 * pi * t)
            steps.append((point(t, 24 + r), h * r, h * r, c))
    steps.extend([(point(1.0, 30.0), 5.6, 5.6, "70646d"), (point(1.03, 30.0), 4.0, 4.0, "4b414d")])
    toe = art.tube(steps, X, 9)
    # Short curved keratin hooks; the tip returns to the bark instead of
    # dangling in air. The first two sections disappear inside the scute.
    hook = [
        (point(1 + du / (sweep + 7), d), w, h, c)
        for du, d, w, h, c in [
            (-6.0, 30.0, 3.1, 3.3, "373138"),
            (1.0, 31.0, 4.1, 4.3, "29252b"),
            (9.0, 32.3, 4.3, 4.1, "38363d"),
            (17.0, 32.6, 3.8, 3.6, "343238"),
            (26.0, 31.9, 2.95, 3.0, "25242b"),
            (33.0, 30.2, 2.16, 2.2, "1b1a21"),
            (39.0, 27.5, 1.16, 1.38, "1a1820"),
            (42.0, 24.0, 0.34, 0.41, "19181c"),
        ]
    ]
    return join([toe, art.tube(hook, X, 9)])


def _foot():
    palm = art.loft(
        [
            (38, y, z, w, d, tone)
            for y, z, w, d, tone in [
                (0.15, 1, 8, 8, "574950"),
                (2, 1, 11, 13, "594e56"),
                (6, 1, 13.6, 15, "7c727e"),
                (10, 2, 13, 13, "817886"),
                (14, 3, 10.5, 10, "9c909b"),
                (17, 4, 6, 5, "6a616e"),
            ]
        ],
        14,
    )
    return palm


def build(skin):
    """Generate one palette. No offsets or rig transforms are applied."""
    P = tuple(map(rgb, SWATCHES[skin]))
    R = Random(gull.SEED)
    body, neck = _chest(P, R), _chest(P, R, True)
    eyes, lids = _eyes()
    beak, jaw = _bill()
    leg, foot = _leg(P, R), _foot()
    parts = {
        "body": body,
        "neck": neck,
        "head": join([_head(P, R), lids]),
        "eyes": eyes,
        "beak": beak,
        "jaw": jaw,
        "leg.L": mirror(leg),
        "leg.R": leg,
        "foot.L": mirror(foot),
        "foot.R": foot,
    }
    for front, label in [(True, "toes"), (False, "rear")]:
        pair = join([_digit(front, outer) for outer in (True, False)])
        parts[label + ".R"] = pair
        parts[label + ".L"] = mirror(pair)
    return parts
