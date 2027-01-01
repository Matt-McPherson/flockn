"""Basalt drake. Seeded BlockN portrait; xyz in the parent assembly's bind units.

p = abscissa on the side study; +Y up, +X animal's right, forward -Z.
Every component of each triangle soup is a closed, CCW solid. Last six
attributes per corner are the unit normal and pigment (nonlinear sRGB).
"""

from functools import lru_cache
from math import cos, pi

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn.anatomy import bridge, join, mirror, mix, pair, rgb, ring, smooth, surface, unit

SEED = 1871
X, Y, Z = np.eye(3)
HEAD = np.array([0.0, 318.0, -389.0])
JAW = np.array([0.0, 314.0, -424.0])
EYES = {"R": np.array([34.1, 335.0, -447.0]), "L": np.array([-34.1, 335.0, -447.0])}
MATERIALS = {
    "head_": ["basalt skin", 0.8],
    "jaw_": ["ventral scutes", 0.78],
    "horn_": ["keratin", 0.56],
    "jaw_fangs": ["ivory", 0.56],
    "eye_": ["cornea", 0.18],
}


def pt(p, y, x):
    return np.array([x, y, p - 570.0], float)


@lru_cache(None)
def rim(n):
    return ring(n)


def solid(v, f, col):
    """Angle-weighted normals with a split at hard internal creases."""
    v = np.asarray(v)
    f = np.asarray(f, dtype=int)
    a, b, c = v[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    if (a * cross).sum() < 0:
        f = f[:, ::-1]
        cross = -cross
    norm = unit(cross)
    t = surface(v, f, np.clip(col, 0, 1))
    sharp = (norm[:, None, :] * t[:, :, 3:6]).sum(2) < 0.14
    t[:, :, 3:6][sharp] = np.broadcast_to(norm[:, None, :], t[:, :, 3:6].shape)[sharp]
    return t


def loft(rr, colors, loop=False):
    """Sweep a set of compatible rings closed or end-to-end."""
    rings = np.asarray(rr, float)
    m, n, _ = rings.shape
    v = rings.reshape(-1, 3)
    cols = np.asarray(colors)
    if cols.ndim == 2:
        cols = cols[:, None, :]
    cols = np.broadcast_to(cols, rings.shape)
    c = cols.reshape(-1, 3)
    f = []
    for k in range(m - 1):
        f.extend(bridge(k * n, (k + 1) * n, n))
    if loop:
        f.extend(bridge((m - 1) * n, 0, n))
    else:
        v = np.vstack((v, rings[0].mean(0), rings[-1].mean(0)))
        c = np.vstack((c, cols[0].mean(0), cols[-1].mean(0)))
        for i in range(n):
            j = (i + 1) % n
            f.extend([(m * n, j, i), (m * n + 1, (m - 1) * n + i, (m - 1) * n + j)])
    return solid(v, f, c)


def tube(path, radii, tones, n=8, span=X):
    p = np.asarray(path)
    d = unit(np.gradient(p, axis=0))
    b = unit(np.cross(d, span))
    a = np.cross(b, d)
    r = np.asarray(radii)
    r = np.c_[r, r] if r.ndim == 1 else r
    s, t = rim(n).T
    rows = (
        p[:, None, :]
        + (r[:, 0, None] * s)[:, :, None] * a[:, None, :]
        + (r[:, 1, None] * t)[:, :, None] * b[:, None, :]
    )
    return loft(rows, [rgb(c) if isinstance(c, str) else c for c in tones])


# p, half-width, skull roof, upper lip, space between lips, chin, chin width ratio
STATIONS = np.array(
    [
        [37.8, 2.8, 311.0, 304.2, 2.4, 301.1, 0.7],
        [38.5, 5.7, 315.0, 303.3, 2.4, 300, 0.73],
        [40.0, 8.5, 318.1, 302.7, 2.6, 298, 0.75],
        [43.0, 11.1, 320.4, 303.65, 3.9, 295, 0.77],
        [47.0, 12.5, 321.1, 304.4, 4.55, 293, 0.86],
        [52.0, 13.2, 321.7, 304.7, 4.75, 291.7, 0.96],
        [57.0, 13.6, 322.4, 305.5, 5.1, 291.4, 1.01],
        [61.0, 14.1, 323.2, 305.75, 4.8, 292.0, 0.993],
        [67.0, 15.3, 324.6, 306.0, 4.1, 292.8, 0.975],
        [78.0, 17.45, 327.1, 307.5, 4.35, 294.3, 0.96],
        [87.0, 19.4, 329.0, 309.1, 4.1, 294.6, 0.982],
        [96.0, 22.1, 331.45, 311.6, 3.7, 294.2, 0.973],
        [104.0, 25.0, 334.6, 314.6, 3.65, 293.9, 0.958],
        [111.0, 27.4, 337.0, 317.4, 3.4, 293.4, 0.955],
        [117.0, 30.6, 339.8, 319.0, 3.0, 292.9, 0.96],
        [123.0, 34.5, 342.0, 320.0, 2.5, 292.6, 0.963],
        [130.0, 37.2, 344.0, 319.65, 1.9, 292.6, 0.967],
        [138.0, 40.25, 346.1, 318.2, 0.65, 292.3, 0.965],
        [145.0, 42.25, 347.45, 317.0, -0.7, 292.9, 0.957],
        [156.0, 44.9, 348.8, 315.0, -1.7, 294.0, 0.924],
        [167.0, 45.6, 350.0, 313.0, -1.3, 295.8, 0.89],
        [179.0, 42.3, 350.7, 312.0, -1.0, 298.0, 0.84],
        [191.0, 36.0, 348.0, 311.0, -0.8, 301.0, 0.78],
        [202.0, 24.0, 341.0, 311.2, -0.5, 305.0, 0.72],
        [209.0, 11.0, 332.0, 312.0, -0.2, 308.0, 0.66],
    ]
)
STATIONS[:, 4] *= 0.88
PROFILE = PchipInterpolator(STATIONS[:, 0], STATIONS[:, 1:])


def hull(jaw=False):
    # Labial corner, malar arch, orbital recess and independent vaulted palate.
    if jaw:
        ps = np.r_[44.5, 45.0, 46.0, np.linspace(47.5, 172.0, 46), 177.0, 181.0, 184.0]
        cross = np.array(
            [
                [1, 0],
                [1.008, 0.116],
                [0.98, 0.35],
                [0.925, 0.55],
                [0.81, 0.716],
                [0.663, 0.831],
                [0.47, 0.927],
                [0.238, 0.98],
                [0.0, 1.0],
            ]
        )
    else:
        ps = np.r_[
            37.8,
            38.5,
            39.5,
            41.0,
            np.linspace(42.5, 68.0, 14),
            np.linspace(71.0, 171.0, 39),
            177.0,
            184.0,
            191.0,
            199.0,
            205.0,
            209.0,
        ]
        cross = np.array(
            [
                [0.97, 0],
                [0.992, 0.086],
                [1.0, 0.18],
                [0.994, 0.32],
                [0.962, 0.47],
                [0.927, 0.61],
                [0.86, 0.74],
                [0.76, 0.84],
                [0.607, 0.907],
                [0.429, 0.969],
                [0.214, 0.987],
                [0, 1.0],
            ]
        )
    cx, h = np.vstack((cross, cross[-2::-1] * [-1.0, 1.0])).T
    rows = []
    pig = []
    for p in ps:
        r, top, lip, gap, chin, frac = PROFILE(p)
        cheek = smooth(107.0, 154.0, p)
        if jaw:
            toe = smooth(44.0, 53.0, p)
            end = smooth(185.0, 166.0, p)
            r *= frac * (0.22 + 0.78 * np.sqrt(toe)) * (0.35 + 0.65 * end)
            lip = lip - gap + 0.15
            chin = lip - (lip - chin) * (0.15 + 0.85 * np.sqrt(toe)) * (0.3 + 0.7 * end)
            y = lip - (lip - chin) * h
            x = r * cx
            offset = 0.57 + smooth(60.0, 120.0, p) * 1.45
            palate = lip - offset
            incol = mix(rgb("754849"), rgb("4a2925"), cheek)
            color = mix(rgb("674f40"), rgb("96785a"), h)
            color = mix(color, rgb("4b4440"), cheek * (1.0 - h) ** 1.6)
        else:
            y = lip + (top - lip) * h
            x = r * cx
            # Lateral recesses under the brows and nasal valving folds
            d = np.exp(-(((p - 124.0) / 10.5) ** 2) - ((y - 335.0) / 6.3) ** 2)
            nares = np.exp(-(((p - 50.2) / 5.6) ** 2) - ((y - 316.0) / 4.13) ** 2)
            x -= np.sign(x) * np.minimum(abs(x) * 0.26, 4.15 * d + 3.0 * nares)
            palate = lip + 1.7 + 0.32 * cheek
            incol = mix(rgb("522c26"), rgb("31191d"), cheek)
            color = mix(rgb("665545"), rgb("474542"), smooth(0, 0.40, h))
            color = mix(color, rgb("595551"), smooth(0.41, 1.0, h))
            color *= 1.0 - np.maximum(nares, d)[:, None] * 0.33
        skin = np.c_[x, y, np.full_like(y, p - 570.0)]
        u = np.array([-0.878, -0.714, -0.49, -0.24, 0.0, 0.24, 0.49, 0.714, 0.878])
        ym = lip + (palate - lip) * (0.85 - 0.6 * u * u)
        mouth = np.c_[r * u, ym, np.full_like(u, p - 570.0)]
        # Slight asymmetry and colour variation on the broad cheekbone.
        wobble = (
            np.sin(p * 0.43 + 2.7 * h + cx * 5.4) * np.sin(5 * h + cx * 1.4) * h * (1.0 - h) * 2.4
        )
        skin[:, 0] += 0.53 * wobble * cx
        color *= 1 + 0.074 * wobble[:, None]
        rows.append(np.vstack((skin, mouth)))
        pig.append(np.vstack((color, [incol] * len(u))))
    return loft(rows, pig)


# The hard palate is flanked by two rows of separate rooted teeth. Large
# lower canines stride outside the upper lip; opposing teeth interdigitate.
def dentition(low):
    rng = np.random.default_rng(SEED + int(low))
    if low:
        teeth = [
            (45.7, 4.5),
            (47.2, 5.2),
            (49.0, 4.2),
            (52.5, 3.3),
            (57.7, 10.35),
            (64.0, 3.5),
            (70.0, 3.6),
            (76.0, 3.49),
            (84.3, 3.75),
        ]
        # Stagger the final molar relative to its antagonist at station 122.
        teeth.extend((p, rng.uniform(2.0, 3.95)) for p in [*np.linspace(89.0, 118.7, 10), 120.72])
    else:
        teeth = [
            (41.5, 3.6),
            (42.6, 4.0),
            (44.9, 5.45),
            (49.0, 4.0),
            (52.15, 5.55),
            (61.1, 3.8),
            (66.8, 4.2),
            (72.2, 3.55),
            (80.0, 6.8),
        ]
        teeth.extend((p, rng.uniform(2.3, 4.2)) for p in np.linspace(86.6, 122.0, 12))
    pieces = []
    for j, (p, l) in enumerate(teeth):
        r, top, lip, gap, chin, frac = PROFILE(p)
        faceout = (low and j == 4) or (not low and j in (2, 4, 8))
        if low and not faceout:
            l *= 0.61 if j >= 5 else 0.735
        if not low and not faceout:
            l *= 0.81
        y = lip - gap if low else lip
        if low:
            r *= frac * (0.22 + 0.78 * np.sqrt(smooth(44.0, 53.0, p)))
        rad = min(l * 0.225, 1.05) if not faceout else l * 0.244
        x = r - (1.43 + rad + rng.uniform(-0.38, 0.65)) if not faceout else r + 0.38 * rad
        q = pt(p, y, x)
        sign = 1 if low else -1
        root = -max(0.31, 1.57 / l)
        path = [
            q
            + np.array(
                [
                    (-0.72 + 0.93 * np.sin(t * pi)) if faceout else -0.1 * t,
                    sign * l * t,
                    (0.69 * t + 0.75 * t * t) * l * 0.158,
                ]
            )
            for t in [root, 0.06, 0.32, 0.67, 0.9, 1.0]
        ]
        sizes = rad * np.array([0.68, 1.0, 0.93, 0.63, 0.27, 0.052])
        tones = ["795844", "9f7351", "bf956a", "d1ad7d", "d7bc8d", "e3d0ac"]
        pieces.append(tube(path, sizes, tones, 9 if faceout else 6))
    return pair(join(pieces))


def palate():
    # A muscular pad and fine, slightly divided tongue tip set into the mandible.
    rows = []
    colors = []
    for p in [50, 52, 55, 59, 64, 71, 79, 89, 99, 110, 121, 129, 137, 143, 151]:
        r, top, lip, gap, chin, frac = PROFILE(p)
        u, v = rim(14).T
        y = lip - gap - 0.85
        w = r * (0.16 + 0.55 * smooth(49, 69, p)) * (0.23 + 0.77 * smooth(153, 128, p))
        h = 1.49 + smooth(52.0, 111.0, p) * 1.13
        rows.append(
            np.c_[u * w, y + h * v - 0.53 * np.exp(-u * u * 25), np.full_like(v, p - 570.0)]
        )
        colors.append(
            mix(rgb("48262c"), rgb("8f5550"), smooth(-0.2, 0.87, v))
            * (0.74 + 0.245 * smooth(149, 53, p))
        )
    return loft(rows, colors)


def eye():
    # Cornea and pupil are a single smooth optical cap, no pigment highlight.
    q = EYES["R"]
    N = unit([1.0, 0.035, -0.42])
    U = unit(np.cross(Y, N))
    V = np.cross(N, U)
    n = 28
    x, y = rim(n).T
    # Vivid amber limbal ring, lighter lower arc. Tilt follows brow line.
    u = 6.1 * x
    v = (3.82 - 0.53 * y) * y - 0.224 * u

    def pos(u, v, d=0):
        depth = np.sqrt(9.15**2 - u * u - v * v) - 7.75 + d
        return q + np.outer(u, U) + np.outer(v, V) + np.outer(depth, N)

    rings = []
    cols = []
    # Nested rings, all mapped to shared angular stations for a smooth seal.
    for width, height, a, b in [
        (0.036, 0.63, "17120c", "1c140e"),
        (0.108, 0.875, "120e0b", "211a11"),
        (0.149, 0.917, "563817", "b37532"),
        (0.4, 0.948, "9c5f26", "f0b257"),
        (0.61, 0.968, "ac752d", "edb661"),
        (0.71, 0.983, "704821", "af7432"),
        (0.81, 0.995, "332318", "6c4826"),
        (1.0, 1.0, "16120e", "3e2f22"),
    ]:
        rings.append(pos(u * width, (v + 0.224 * u) * height - 0.224 * u * width))
        streak = 0.93 + 0.112 * np.sin(np.arange(n) * 14.62 + 3.2)
        tint = mix(rgb(a), rgb(b), smooth(1.0, -0.7, y)) * streak[:, None]
        cols.append(0.82 * tint + 0.18 * tint.mean(axis=1, keepdims=True))
    rings.append(q + np.outer(u * 0.96, U) + np.outer(v * 0.96, V) - 6.7 * N)
    cols.append([rgb("211818")] * n)
    cap = loft(rings, cols)
    for sec in [cap[: (len(rings) - 2) * n * 2], cap[-2 * n :: 2]]:
        sec[:, :, 3:6] = unit(sec[:, :, :3] - q + 7.75 * N)
    collar = []
    paint = []
    for f, g, d, a, b in [
        (0.95, 0.95, -2.7, "1b1412", "1f1817"),
        (0.958, 0.934, 0.04, "211915", "201815"),
        (1.03, 1.01, 0.48, "372d25", "4a3929"),
        (1.15, 1.16, 0.69, "4c4438", "605446"),
        (1.27, 1.28, 0.14, "2f2b26", "463a30"),
        (1.39, 1.39, 0.36, "544e46", "554b3d"),
        (1.51, 1.58, 0.05, "403d39", "383330"),
        (1.78, 1.92, -1.6, "4d4743", "4b423a"),
        (2.0, 2.24, -7.0, "3c3834", "3a332d"),
    ]:
        points = pos(u, v, d) + np.outer(u * (f - 1), U) + np.outer(v * (g - 1), V)
        collar.append(points)
        paint.append(mix(rgb(a), rgb(b), smooth(1, -1, y)))
    return cap, loft(collar, paint, True)


def horn(side):
    # Transport a fluted, subtly off round cross section along a backward arc;
    # short fine rings interrupt the pale raised keratin seams near the root.
    rng = np.random.default_rng(SEED + 78 + int(side))
    route = np.array(
        [
            [140, 341.0, 28.0, 12.1],
            [156, 345.1, 33.5, 12.6],
            [174.0, 353.0, 40.0, 11.7],
            [189.0, 361.0, 46.0, 10.3],
            [208.0, 367.0, 50.0, 9.5],
            [226.0, 370.0, 54.0, 8.8],
            [247.0, 372.0, 58.5, 7.6],
            [268.0, 373.7, 63.7, 6.15],
            [285.0, 378.0, 69.2, 4.71],
            [301.0, 385.1, 73.0, 3.42],
            [313.0, 392.3, 76.0, 2.03],
            [322.0, 398.9, 78.0, 0.33],
        ]
    )
    if side:
        route[:, 1] += smooth(158.0, 321.0, route[:, 0]) * -2.17
    axis = CubicSpline(route[:, 0], route[:, 1:], bc_type="natural")
    base = []
    for p in [140.0, 145.0, 150.0, 155.0, 160.0, 165.0, 170.0, 174.0, 177.0, 180.0, 184.0]:
        base.append((p, 1.0, 0.94))
    for p in [
        188.0,
        198.0,
        205.0,
        212.0,
        220.0,
        227.0,
        233.0,
        242.0,
        252.0,
        260.0,
        269.0,
        281.0,
        292.0,
    ]:
        base.extend(
            [
                (p - 1.51, 1.0, 0.90),
                (p - 0.65, 1.027, 1.24),
                (p, 0.967, 0.67),
                (p + 0.58, 0.992, 0.91),
            ]
        )
    base.extend([(p, 1.0, 1.02) for p in [296.0, 301.0, 305.0, 310.0, 314.0, 317.0, 320.0, 322.0]])
    m = 16
    u, v = rim(m).T
    angle = np.linspace(0, 2 * pi, m, endpoint=False)
    grooves = np.cos(angle * 7.0 + 0.416) * 0.022 + rng.normal(0, 0.017, m)
    shade = grooves * 6.8 + 1.0
    rows = []
    pigment = []
    for p, k, f in base:
        y, x, r = axis(p)
        dy, dx, _ = axis(p, 1)
        d = unit([dx, dy, 1])
        b = unit(np.cross(d, X))
        a = np.cross(b, d)
        wobble = 0.58 * np.sin(2 * angle + 0.09 * p) + 0.20 * np.sin(4 * angle + 0.17 * p)
        rad = (1 + grooves + rng.uniform(-0.019, 0.019, m)) * k * r
        row = (
            pt(p, y, x)
            + np.outer(rad * u, a)
            + np.outer(rad * v * 1.044, b)
            + np.outer(wobble * r / 10.0, d)
        )
        rows.append(row)
        col = mix(rgb("4c4037"), rgb("967861"), smooth(220.0, 333.0, p))
        pigment.append(col * ((shade + rng.uniform(-0.102, 0.102, m)) * f)[:, None])
    t = loft(rows, pigment)
    return mirror(t) if side else t


def spurs():
    # Lower two angular gular spurs are attached to the jaw and pivot with it.
    paths = [
        [
            (141, 329, 31, 5.0),
            (151, 328, 42, 4.6),
            (164, 327.2, 50.0, 3.63),
            (176, 328.0, 58.0, 2.91),
            (189, 331.6, 62.0, 1.59),
            (211.0, 340.0, 68.0, 0.23),
        ],
        [
            (146, 322.0, 33.0, 4.25),
            (159, 321.3, 43.0, 5.5),
            (173.0, 319.0, 50.0, 4.15),
            (191, 317.6, 58.0, 3.1),
            (207.0, 314.1, 66.0, 2.02),
            (225, 309.0, 74.0, 0.19),
        ],
        [
            (140, 312.0, 32.0, 5.1),
            (157.0, 310.0, 43.0, 5.83),
            (168.0, 305.0, 49.0, 4.3),
            (178.0, 299.0, 55.0, 3.1),
            (185.0, 293.0, 58.0, 1.7),
            (194.0, 282.0, 62.0, 0.21),
        ],
        [
            (133.0, 304.0, 33.0, 3.3),
            (143.0, 304.0, 38.0, 3.8),
            (152.0, 302.0, 43.0, 2.9),
            (159.0, 299.0, 46.0, 1.65),
            (166.0, 294.0, 50.0, 0.16),
        ],
        [
            (112.0, 302.0, 21.0, 2.7),
            (119.0, 302.0, 27.0, 3.15),
            (128.0, 301.0, 33.0, 2.7),
            (133.0, 299.0, 36.0, 1.46),
            (138.0, 295.0, 38.0, 0.16),
        ],
    ]
    out = []
    for route in paths:
        pos = []
        width = []
        colors = []
        section = CubicSpline([x[0] for x in route], [x[1:] for x in route], bc_type="natural")
        for t in np.linspace(0, 1, 14):
            p = route[0][0] + t * (route[-1][0] - route[0][0])
            y, x, r = section(p)
            pos.append(pt(p, y, x))
            width.append(r * (1 + 0.067 * cos(24.0 * t) * (1.0 - t)))
            colors.append(mix(rgb("493f37"), rgb("a28b6f"), t) * (0.92 + 0.11 * cos(24 * t)))
        out.append(tube(pos, width, colors, 9))
    return pair(join(out[:2])), pair(join(out[2:]))


def contact(mesh):
    """Seat secondary armour on the *actual* loft, not its ideal envelope."""
    a, b, c = mesh[:, :, :3].transpose(1, 0, 2)
    A = b - a
    B = c - a

    def attach(target, normal):
        n = unit(normal)
        o = target + n * 114.0
        h = np.cross(-n, B)
        det = (A * h).sum(1)
        ok = det > 1.0e-6
        inv = 1.0 / np.where(ok, det, 1.0)
        w = o - a
        u = (w * h).sum(1) * inv
        q = np.cross(w, A)
        v = (q @ (-n)) * inv
        t = (q * B).sum(1) * inv
        good = ok & (u >= -1.0e-7) & (v >= -1.0e-7) & (u + v <= 1.0 + 1.0e-7) & (t > 0)
        assert good.any(), (target, normal)
        i = np.argmin(np.where(good, t, np.inf))
        hit = o - t[i] * n
        axis = unit(np.array([1.0 - u[i] - v[i], u[i], v[i]]) @ mesh[i, :, 3:6])
        return hit, axis

    return attach


def valve():
    # Dark intakes inside raised, sinuous nasal rims. The underlying cranium
    # is recessed in this footprint to keep the valve throat in shadow.
    center = pt(50.15, 316.0, 10.81)
    normal = unit([0.85, 0.64, -0.32])
    side = unit(np.cross(normal, [0.11, 0.84, 1.0]))
    along = np.cross(side, normal)
    n = 19
    s, t = rim(n).T
    t = t * (0.99 + 0.14 * s) + 0.11 * s**2
    rows = []
    ink = []
    for r, h, z, a, b in [
        (10.2, 6.5, -4.9, "403832", "433a31"),
        (8.85, 5.25, -1.55, "50443a", "5b534d"),
        (7.15, 4.38, 0.31, "625547", "5b534a"),
        (6.06, 3.62, 0.95, "776657", "736253"),
        (5.46, 2.77, 0.91, "45382e", "5b5046"),
        (5.08, 2.59, 0.53, "271c19", "382d26"),
        (4.63, 2.21, 0.07, "171313", "1c1413"),
        (3.12, 1.35, -0.18, "0c0a09", "0c0a09"),
    ]:
        rimline = (
            center
            + np.outer(s * r, along)
            + np.outer(t * h, side)
            + np.outer(z - 0.027 * (s * r) ** 2 + 0.18 * np.sin(t * 7), normal)
        )
        rows.append(rimline)
        ink.append(mix(rgb(a), rgb(b), 0.5 - 0.5 * t))
    return loft(rows, ink)


def supraorbital():
    # Continuous bone ledge over the orbit, raised towards the temples.
    rows = []
    cols = []
    stations = [
        (88, 17.5, 326.0, 330.0),
        (92, 20.0, 326.0, 333.0),
        (97, 23.5, 326.8, 335.5),
        (103, 27.0, 329.0, 338.6),
        (110, 31.0, 331.0, 341.5),
        (115, 34.8, 333.0, 343.0),
        (119, 36.7, 334.8, 344.5),
        (123, 38.6, 337.1, 345.7),
        (129, 40.8, 339.0, 346.9),
        (136, 43.9, 340.0, 348.0),
        (144, 46.1, 340.7, 349.2),
        (152, 47.4, 341.6, 351.4),
        (161, 47.65, 342.25, 353.0),
        (169, 46.0, 343.0, 354.3),
        (177.0, 42.0, 345.0, 354.0),
    ]
    for p, r, base, top in stations:
        h = top - base
        sweep = np.array(
            [
                [1.0, 0.31],
                [0.963, 0.51],
                [0.818, 0.76],
                [0.635, 0.98],
                [0.43, 1.03],
                [0.24, 0.79],
                [0.216, 0.2],
                [0.7, 0.04],
                [0.865, 0.016],
                [0.96, 0.08],
            ]
        )
        row = np.c_[r * sweep[:, 0], base + sweep[:, 1] * h, np.full(len(sweep), p - 570.0)]
        rows.append(row)
        cols.append(
            [
                rgb(c)
                for c in [
                    "57493b",
                    "66584a",
                    "625954",
                    "5b544b",
                    "4b4542",
                    "514a44",
                    "3f3b38",
                    "302721",
                    "312821",
                    "473c32",
                ]
            ]
        )
    return loft(rows, cols)


def scute(rng, p, n, d, length, width, relief, color="696158", kick=0.18, thorn=False, small=False):
    """Asymmetric chipped osteoderm. Root buried in the contact plane,
    lower edge and a separate worn face with a short, raised trailing keel.
    """
    d = unit(d - n * (d @ n))
    d = unit(d + rng.uniform(-0.093, 0.093) * np.cross(n, d))
    u = np.cross(n, d)
    length *= rng.uniform(0.92, 1.11)
    width *= rng.uniform(1.0, 1.33)
    relief *= rng.uniform(0.72, 0.98)
    contour = np.array(
        [
            [1.0, -0.08],
            [0.63, 0.71],
            [-0.12, 0.94],
            [-0.63, 0.77],
            [-0.94, 0.17],
            [-0.72, -0.68],
            [-0.21, -0.96],
            [0.57, -0.81],
        ]
    )
    if small:
        contour = contour[[0, 1, 3, 4, 5, 6, 7]]
    outline = contour * rng.uniform(0.82, 1.115, contour.shape)
    if thorn:
        outline[0, 0] = 1.175
        outline[[1, -1], 0] *= 0.67
    s, t = outline.T
    wave = rng.uniform(-0.25, 0.19, len(s))
    mottling = rng.uniform(0.81, 1.16, len(s))
    rr = []
    ink = []
    base = rgb(color) * rng.uniform(0.86, 1.06)
    for k, level, brightness in [(0.89, -1.10, 0.56), (1.0, 0.16, 0.8), (0.82, 0.585, 1.05)]:
        tip = 0.0 if level < 0 else 0.064
        jag = wave + (0.245 * np.abs(s) if level > 0 else 0.0)
        height = relief * (level + jag - 0.28 * t * t) + 0.69 * kick * length * s
        if thorn:
            height += length * 0.19 * np.maximum(s, 0) ** 2
        rr.append(
            p
            + np.outer(length * (s * k + tip * s.clip(0) ** 3), d)
            + np.outer(width * k * t, u)
            + np.outer(height, n)
        )
        ink.append((brightness * mottling * (1.0 + np.maximum(0.0, s) * 0.108))[:, None] * base)
    # Lifted keel over a basal cap; the edge is lighter than the broad face.
    count = len(s)
    rows = np.vstack((np.vstack(rr), rr[0].mean(0), p + relief * n + 0.096 * length * d))
    hues = np.vstack((np.vstack(ink), base * 0.57, base * 0.89))
    f = bridge(0, count, count) + bridge(count, count * 2, count)
    for i in range(count):
        j = (i + 1) % count
        f.extend([(3 * count, j, i), (3 * count + 1, 2 * count + i, 2 * count + j)])
    return solid(rows, f, hues)


def armour(top, chin, brow):
    rng = np.random.default_rng(SEED)
    skull = contact(top)
    mandible = contact(chin)
    shelf = contact(brow)
    bits = []
    crest = []
    muzzle = []
    jaw = []
    lower = []
    cheek = []
    for p, x, l, w, h, lift, thorn in [
        (50, 0, 6.0, 3.9, 1.51, 0.1, False),
        (58, 0, 6.6, 5.0, 1.82, 0.18, False),
        (68, 0, 8.9, 6.2, 1.91, 0.19, False),
        (81.5, 0, 10, 7.2, 2.27, 0.21, False),
        (95, 0, 10, 6.65, 2.6, 0.24, False),
        (108, 0, 11.9, 7.5, 2.95, 0.43, True),
        (122.0, 0, 13.1, 8.0, 3.31, 0.36, True),
        (138.0, 0, 14.0, 9.1, 3.72, 0.49, True),
        (154.0, 0, 12.6, 10.3, 3.9, 0.255, True),
        (168.0, 0, 13.0, 8.8, 3.47, 0.25, True),
    ]:
        a, n = skull(pt(p, 330, x), Y)
        crest.append(scute(rng, a, n, Z, l, w, h, "6a6259", lift, thorn))
    # Lateral cranium, cresting over the base of the horns.
    for p, x, l, w, h, lift, thorn in [
        (54, 6.3, 5, 3.5, 1.45, 0.1, False),
        (62.0, 8.0, 6.8, 4.8, 1.42, 0.15, False),
        (72.0, 10.0, 8.8, 4.45, 1.6, 0.14, False),
        (84.0, 12.0, 9.0, 5.4, 1.8, 0.19, False),
        (97.5, 15.0, 11.0, 7.2, 2.1, 0.17, False),
        (111, 16.5, 10.25, 8.0, 2.7, 0.31, True),
        (124.0, 17.5, 12.0, 9.0, 3.25, 0.21, True),
        (138.0, 18.0, 14.0, 9.0, 3.85, 0.29, True),
        (154.0, 20.0, 14.0, 9.4, 3.55, 0.225, True),
        (170.0, 19.0, 14.0, 8.3, 3.61, 0.22, True),
    ]:
        a, n = skull(pt(p, 330, x), Y)
        bits.append(scute(rng, a, n, Z + 0.13 * X, l, w, h, "615851", lift, thorn))
    # Overlapping superciliary shields overhanging the sclera.
    for p, x, l, w, h, lift in [
        (93.0, 17.6, 7, 3.7, 1.7, 0.16),
        (101.0, 21.0, 7.9, 4.75, 2.0, 0.17),
        (110.0, 26.0, 8.0, 5.53, 2.55, 0.2),
        (120.0, 30.2, 9.55, 6.39, 2.32, 0.21),
        (131.0, 34.0, 10.0, 6.67, 2.54, 0.27),
        (143.0, 37.5, 10.0, 7.0, 2.85, 0.32),
        (156.0, 39.0, 11.9, 6.5, 2.8, 0.19),
        (167.0, 38.0, 11.3, 6.6, 2.53, 0.21),
    ]:
        a, n = shelf(pt(p, 340.0, x), Y)
        bits.append(scute(rng, a, n, Z + 0.21 * X, l, w, h, "726458", lift, p in [131.0, 156.0]))
    for p, y, l, w, h, diry in [
        (97.0, 329.0, 6.1, 2.62, 1.12, 0.44),
        (105.0, 331.5, 7.16, 2.65, 1.21, 0.49),
        (114.0, 335.6, 7.2, 2.85, 1.49, 0.42),
        (123.0, 339.63, 6.0, 2.5, 1.65, 0.4),
        (131.0, 342.25, 6.05, 2.42, 1.69, 0.31),
        (141.0, 343.54, 8.0, 2.5, 1.58, 0.19),
        (151.0, 344.0, 9.3, 2.72, 1.8, 0.19),
        (164.0, 345.01, 10.0, 3.22, 1.95, 0.11),
    ]:
        a, n = shelf(pt(p, y, 30), X)
        bits.append(scute(rng, a, n, Z + diry * Y, l, w, h, "786852", 0.12))
    # Snout and labial band. Each scute is seated on the actual moving surface.
    for p in np.arange(43.5, 121, 5.24):
        r, top_y, lip, gap, chin_y, frac = PROFILE(p)
        a, n = skull(pt(p, lip + 1.53, 16), X)
        muzzle.append(scute(rng, a, n, Z + 0.19 * Y, 3.24, 1.88, 0.84, "776450", 0.094, small=True))
    for p in np.arange(49.5, 132, 5.22):
        r, top_y, lip, gap, chin_y, frac = PROFILE(p)
        a, n = mandible(pt(p, lip - gap - 2.16, 16), X)
        lower.append(scute(rng, a, n, Z + 0.18 * Y, 3.24, 2.12, 0.75, "927154", 0.09, small=True))
    for p in [61, 68.1, 76, 83, 91, 100.3, 110.0]:
        r, high, lip, _, _, _ = PROFILE(p)
        a, n = skull(pt(p, (high + lip) * 0.5 + 1.3, 12.0), X)
        muzzle.append(scute(rng, a, n, Z + 0.27 * Y, 5.65, 2.39, 0.96, "60554d", 0.065))
    for p, y, l, w, h, tilt in [
        (114.0, 323.0, 7.21, 3.31, 1.66, -0.04),
        (123.0, 324.1, 8.4, 3.2, 1.55, -0.06),
        (134.0, 323.55, 9.2, 4.63, 1.73, -0.14),
        (145.0, 324.9, 10.3, 5.11, 2.2, -0.23),
        (137.6, 331.6, 7.48, 4.2, 1.75, 0.12),
        (147.6, 334.0, 8.13, 4.33, 2.3, 0.08),
        (158.0, 335.0, 10.0, 5.6, 2.47, 0.03),
        (166.0, 337.0, 9.83, 4.7, 2.62, 0.22),
        (151.0, 319.0, 8.47, 3.55, 2.35, -0.26),
        (160.0, 316.0, 8.59, 3.69, 2.62, -0.18),
        (157.0, 328.0, 9.82, 3.64, 2.42, 0.065),
        (167.0, 326.0, 8.49, 3.25, 2.61, 0.11),
        (175.0, 331.0, 10.04, 4.56, 2.76, 0.075),
        (177.0, 319.0, 11.0, 4.29, 2.97, -0.24),
    ]:
        a, n = skull(pt(p, y, 32), X)
        cheek.append(scute(rng, a, n, Z + tilt * Y, l, w, h, "625950", 0.18))
    for p in [55.0, 63.0, 71.0, 81.0, 91.0, 101.0, 111.0, 121.0, 132.0, 142.0, 153.0, 164.0]:
        r, high, lip, gap, low, frac = PROFILE(p)
        m = lip - gap
        a, n = mandible(pt(p, m * 0.39 + low * 0.61, 29), X)
        jaw.append(
            scute(
                rng,
                a,
                n,
                Z + Y * (0.04 if p < 124 else -0.26),
                6.9,
                1.8 + 0.036 * (p - 55.0),
                1.25,
                "8c765c",
                0.08,
            )
        )
    for p, y, l, w in [
        (114.0, 309.0, 8.0, 3.6),
        (125.0, 311.0, 8.21, 4.45),
        (134.0, 310.0, 9.1, 4.24),
        (145.0, 309.0, 9.59, 4.1),
        (152.0, 306.0, 9.0, 4.0),
        (163.0, 306.0, 10.8, 4.1),
    ]:
        a, n = mandible(pt(p, y, 29), X)
        jaw.append(scute(rng, a, n, Z - 0.19 * Y, l, w, 1.45, "766451", 0.114))
    # Shingle fragments and recurved labial shields break up the broad bones.
    for p, y, l, w in [
        (40.0, 308.0, 2.26, 2.43),
        (41.4, 313.4, 2.29, 2.68),
        (45.5, 307.6, 3.6, 2.3),
        (50.9, 308.7, 3.85, 2.33),
        (56.32, 309.59, 3.6, 2.01),
        (62.5, 310.6, 3.77, 2.3),
        (68.1, 312.0, 3.9, 2.63),
        (74.0, 313.6, 3.99, 2.65),
        (81.0, 314.0, 4.37, 3.16),
        (88.2, 315.51, 4.82, 3.42),
        (96.11, 318.7, 4.77, 3.27),
        (103.0, 320.92, 4.38, 2.98),
    ]:
        a, n = skull(pt(p, y, 17.0), X)
        muzzle.append(scute(rng, a, n, Z + 0.25 * Y, l, w, 0.91, "68594b", 0.046, small=True))
    for p, x in [(42.0, 3.9), (45.0, 5.27), (56.0, 4.1), (59.7, 6.8), (62.59, 4.13), (65.01, 6.48)]:
        a, n = skull(pt(p, 320.0, x), Y)
        muzzle.append(scute(rng, a, n, Z + 0.23 * X, 3.51, 2.65, 1.22, "766756", 0.12, small=True))
    for p, y in [
        (106.0, 327.0),
        (110.5, 329.6),
        (114.4, 330.3),
        (119.0, 328.25),
        (124.6, 328.2),
        (130.0, 328.93),
        (133.0, 334.2),
        (138.0, 336.5),
        (143.0, 337.2),
    ]:
        a, n = skull(pt(p, y, 30.0), X)
        cheek.append(scute(rng, a, n, Z + 0.24 * Y, 4.11, 2.31, 0.83, "5a5148", 0.049, small=True))
    for p, rx in [
        (64.0, 0.46),
        (77.0, 0.51),
        (90.0, 0.49),
        (103.0, 0.43),
        (115.0, 0.51),
        (127.0, 0.58),
        (139.0, 0.66),
    ]:
        x = PROFILE(p)[0] * rx
        a, n = mandible(pt(p, 293.0, x), -Y)
        jaw.append(scute(rng, a, n, Z - 0.18 * Y, 8.6, 4.87, 1.91, "8d755d", 0.14))
    for p, le in [
        (58.0, 6.45),
        (72.0, 7.1),
        (85.0, 9.0),
        (101.0, 10.9),
        (116.0, 11.1),
        (131.0, 13.3),
    ]:
        a, n = mandible(pt(p, 294.0, 0.0), -Y)
        thorn = p in [85.0, 116.0]
        jaw_shelf = scute(rng, a, n, Z, le, 5.8, 2.41, "9b8062", 0.32 if thorn else 0.115, thorn)
        lower.append(jaw_shelf)
    # The six central plates are single, not mirror copies along the keel.
    return {
        "head_keels": join(crest),
        "head_plates": pair(join(bits)),
        "head_malar": pair(join(cheek)),
        "head_maxilla": pair(join(muzzle)),
        "jaw_labial": pair(join(lower[:-6])),
        "jaw_shields": pair(join(jaw)),
        "jaw_genial": join(lower[-6:]),
    }


def collar(shaft, left):
    # Independent layered collars rest on each horn; the distal third of the
    # left is intentionally less recurved than the right.
    sample = contact(mirror(shaft) if left else shaft)
    rng = np.random.default_rng(SEED + 4 * int(left))
    bits = []
    for p, y, l, w in [
        (144.0, 339.0, 9.45, 3.57),
        (151.0, 342.0, 10.4, 4.07),
        (158.0, 345.0, 10.72, 4.19),
        (165.0, 348.0, 10.64, 3.92),
        (172.0, 351.0, 9.42, 3.92),
        (152.0, 347.5, 10.42, 3.86),
        (161.0, 351.0, 11.12, 4.39),
        (170.0, 354.0, 11.88, 4.19),
        (149.0, 352.0, 9.13, 4.27),
        (157.5, 355.0, 9.53, 4.73),
        (169.0, 358.0, 9.0, 3.85),
    ]:
        a, n = sample(pt(p, y, 33), X)
        bits.append(scute(rng, a, n, Z + 0.51 * Y, l, w, 1.58, "675b50", 0.116))
    return mirror(join(bits)) if left else join(bits)


def build():
    top = hull()
    chin = hull(True)
    cap, border = eye()
    high, low = spurs()
    brow = supraorbital()
    right = horn(False)
    left = horn(True)
    return {
        "head_cranium": top,
        "jaw_mandible": chin,
        "jaw_tongue": palate(),
        "horn_upper_fangs": dentition(False),
        "jaw_fangs": dentition(True),
        "eye_R_amber": cap,
        "eye_L_amber": mirror(cap),
        "head_orbit": pair(border),
        "horn_R": right,
        "horn_L": left,
        "horn_genal": high,
        "jaw_horn": low,
        "head_collar": join([collar(right, False), collar(left, True)]),
        "head_valve": pair(valve()),
        "head_canthus": pair(brow),
        **armour(top, chin, brow),
    }
