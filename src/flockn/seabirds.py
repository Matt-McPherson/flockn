"""Procedural gull and pelican geometry. Author in mm, output in metres."""

from math import cos, pi, sin, tau
from random import Random

import numpy as np

from . import solids as m

SEED = 1739
PIVOTS = {
    "gull": {
        "body": (0, 0.216, -0.051),
        "head": (0, 0.356, -0.118),
        "left": (-0.046, 0.144, 0.009),
        "right": (0.046, 0.144, 0.009),
    },
    "pelican": {
        "body": (0, 0.313, -0.103),
        "head": (0, 0.730, -0.039),
        "left": (-0.086, 0.173, 0.019),
        "right": (0.086, 0.173, 0.019),
    },
}
WATER = {"gull": 0.151, "pelican": 0.209}

# Swatches are sRGB; the bake converts _plain_ to glTF linear.
# No metallic or emissive materials. Wet optics, satin horn, chalky down.
COLOURS = {
    "snow": "fff9f0",
    "ivory": "f2e8d9",
    "linen": "ded0be",
    "storm": "545666",
    "rain": "686c7a",
    "mist": "838796",
    "slate": "3b3c48",
    "ink": "23222c",
    "coal": "0e0c16",
    "honey": "efa233",
    "maize": "ffcf55",
    "rowan": "c6361c",
    "cider": "b45832",
    "shrimp": "e28b69",
    "coral": "ffba94",
    "cacao": "402a25",
    "chestnut": "643c2d",
    "clove": "89533a",
    "wheat": "eab774",
    "bark": "493d39",
    "sepia": "63534a",
    "umber": "806655",
    "dun": "988074",
    "oyster": "c0a898",
    "ash": "514a4e",
    "pearl": "aa9993",
    "stone": "786c69",
    "ochre": "c58239",
    "saffron": "f3b455",
    "tea": "825126",
    "horn": "46363a",
}
ROUGH = {
    "coal": 0.115,
    "honey": 0.42,
    "maize": 0.37,
    "rowan": 0.42,
    "cider": 0.48,
    "pearl": 0.39,
    "stone": 0.51,
    "ochre": 0.6,
    "saffron": 0.51,
    "horn": 0.39,
    "tea": 0.44,
}
MAT = {key: "aviary_plain_" + key for key in COLOURS}
PAINT = {MAT[k]: (v, 0, ROUGH.get(k, 0.81)) for k, v in COLOURS.items()}
X, Y, Z, U = m.X, m.Y, m.Z, m.unit
V = lambda *args: np.array(args, dtype=float)


# Internal drawing units are mm. Multi-tint solids are wound by the mesh builder as
# a whole before splitting the faces, so there are no co-planar decals.
def _dye(solid, colours):
    (tri,) = m.pieces().pop(solid)
    cols = np.asarray(colours)
    assert len(tri) == len(cols)
    for k in dict.fromkeys(colours):
        m.pieces().setdefault(MAT[k], []).append(tri[cols == k])


def _loft(rows, paint):
    if isinstance(paint, str):
        m.sweep(MAT[paint], rows)
        return
    key = object()
    m.sweep(key, rows)
    n = len(rows[0])
    cols = []
    for i in range(len(rows) - 1):
        for j in range(n):
            cols.extend([paint(i, j)] * 2)
    cols.extend([paint(0, 0), paint(len(rows) - 2, 0)] * (n - 2))
    _dye(key, cols)


def _tube(paint, path, radii, n=7, up=Y):
    p = np.array(path, float)
    t = np.gradient(p, axis=0)
    u, _, _ = m.axes(t[0], up)
    rows = []
    for a, d, r in zip(p, t, radii):
        d = U(d)
        u = U(u - d * (u @ d))
        v = np.cross(d, u)
        rows.append([a + r * (u * cos(tau * j / n) + v * sin(tau * j / n)) for j in range(n)])
    _loft(rows, paint)


def _rings(profile, n, paint, vertical=True):
    """Elliptic loft along Y (collars, heads) or Z (keels, bills)."""
    D, A = (Y, Z) if vertical else (Z, Y)
    rays = np.linspace(0.0, tau, n, endpoint=False)[:, None]
    rows = [
        D * p + A * c + X * rx * np.sin(rays) - A * ra * np.cos(rays) for p, c, rx, ra in profile
    ]
    _loft(rows, paint)


def _sample(profile, t):
    table = np.asarray(profile).T
    return np.array([np.interp(t, table[0], col) for col in table[1:]])


def _feather(
    spine, normal, width, rise, tint, *, shade=None, edge=None, tip=None, lean=0.08, long=False
):
    """Closed, cambered vane. Point roots bed into the skin. Shape the
    shoulder, offset keel, bevelled barbs, and tapered, swept-back tip.
    The long remiges have an extra station for the bend at the primaries.
    """
    if long:
        ts = [0.0, 0.33, 0.65, 0.865, 1.0]
        ws = [0.0, 0.77, 1.0, 0.73, 0.0]
    else:
        ts = [0.0, 0.49, 0.79, 1.0]
        ws = [0.0, 1.0, 0.72, 0.0]
    pts = [spine(t) for t in ts]
    normals = [normal(t) for t in ts] if callable(normal) else [normal] * len(ts)
    vertices = [pts[0]]
    for i, p in enumerate(pts[1:-1], 1):
        d = U(pts[i + 1] - pts[i - 1])
        b = U(np.cross(normals[i], d))
        n = np.cross(d, b)
        w, h = width * 0.5 * ws[i], rise * (1.12 - 0.5 * ts[i])
        # Tips of successive vanes tuck over one another. A slightly
        # skewed rachis breaks up the planar reflection on the two webs.
        a, c = p - w * b, p + w * b
        if edge:
            row = [
                a,
                p - 0.87 * w * b + 0.37 * h * n,
                p + lean * w * b + h * n,
                p + 0.88 * w * b + 0.36 * h * n,
                c,
                p - 0.8 * h * n,
            ]
        else:
            row = [a, p + lean * w * b + h * n, c, p - 0.76 * h * n]
        vertices.extend(row)
    vertices.append(pts[-1])
    faces, cols = [], []
    count = len(row)
    under = shade or tint
    stripe = [edge, tint, under, edge, under, under] if edge else [tint, under, under, under]
    for j in range(count):
        k = (j + 1) % count
        faces.append((0, 1 + k, 1 + j))
        cols.append(stripe[j])
        start = 1
        for i in range(len(pts) - 3):
            end = start + count
            faces.extend([(start + j, start + k, end + k), (end + k, end + j, start + j)])
            cols.extend([stripe[j]] * 2)
            start = end
        faces.append((start + j, start + k, -1))
        cols.append(tip or stripe[j])
    key = object()
    m.add(key, vertices, faces)
    _dye(key, cols)


def _tuft(start, end, out, width, rise, tint, bend=0.0, **kw):
    mid = U(out) * bend
    _feather(
        lambda t: start * (1 - t) + end * t + mid * (4 * t * (1 - t)), out, width, rise, tint, **kw
    )


def _collar(R, profile, tiers):
    """Imbricated down on a vertical loft. A tier gives root, tip,
    half-angle extent from the throat, number, twist, depth, colours.
    """
    for y0, y1, extent, num, twist, rise, colours in tiers:
        for i in range(num):
            angle = ((i + 0.5) * 2 / num - 1) * extent + R.uniform(-0.17, 0.17) * extent / num
            phi = angle + twist * sin(angle)
            bottom = y1 + R.uniform(-0.13, 0.13) * abs(y0 - y1)
            _centre, rx, rz = _sample(profile, (y0 + y1) * 0.5)
            width = (rx * cos(angle) ** 2 + rz * sin(angle) ** 2) * 2.54 * extent / num

            def norm(t):
                a = angle * (1 - t) + phi * t
                return X * sin(a) - Z * cos(a)

            def curve(t):
                y = (1 - t) * y0 + t * bottom
                c, w, h = _sample(profile, y)
                a = angle * (1 - t) + phi * t
                return (
                    y * Y
                    + (c - h * cos(a)) * Z
                    + w * sin(a) * X
                    + norm(t) * (2.15 * t - 0.69) * rise
                )

            tint = R.choice(colours) if not callable(colours) else colours(angle)
            _feather(curve, norm, width, rise, tint, lean=R.uniform(-0.3, 0.3))


# Each mantle section: Z, Y of centre, lateral reach, height radius.
# Remiges travel in the (longitudinal, polar angle) chart of each wing.
GULL_KEEL = [
    (-168, 243, 13, 18),
    (-163, 243, 34, 46),
    (-144, 240, 58, 69),
    (-110, 228, 75, 86),
    (-65, 220, 86, 96),
    (0, 207, 90, 96),
    (62, 199, 82, 82),
    (125, 192, 64, 62),
    (178, 175, 43, 39),
    (226, 156, 19, 11),
]
GULL_MANTLE = [
    (-86, 253, 61, 48),
    (-65, 242, 79, 69),
    (-36, 234, 91, 78),
    (0, 226, 96, 79),
    (53, 218, 91, 76),
    (105, 212, 81, 65),
    (157, 207, 68, 49),
    (209, 194, 51, 36),
    (255, 170, 39, 23),
    (310, 143, 24, 16),
    (362, 126, 5, 4),
]
PELICAN_KEEL = [
    (-349, 348, 21, 22),
    (-336, 341, 64, 65),
    (-306, 329, 109, 103),
    (-249, 313, 148, 135),
    (-165, 309, 172, 155),
    (-56, 304, 186, 170),
    (78, 291, 187, 162),
    (208, 266, 160, 135),
    (317, 230, 129, 102),
    (419, 192, 98, 69),
    (512, 148, 60, 28),
]
PELICAN_MANTLE = [
    (-217, 385, 125, 47),
    (-185, 366, 160, 87),
    (-142, 353, 182, 118),
    (-67, 344, 201, 142),
    (16, 337, 211, 155),
    (116, 320, 209, 162),
    (220, 299, 198, 160),
    (321, 270, 176, 153),
    (407, 239, 150, 140),
    (491, 193, 118, 109),
    (563, 141, 85, 72),
    (631, 84, 43, 18),
]


def _wing(R, side, pel):
    sX = side * X
    chart = PELICAN_MANTLE if pel else GULL_MANTLE

    def normal(v):
        a = v * pi / 2
        return sin(a) * sX + cos(a) * Y

    def skin(z, v):
        c, rx, ry = _sample(chart, z)
        a = v * pi / 2
        return z * Z + (c + ry * cos(a)) * Y + rx * sin(a) * sX

    # The folded upper arm. Roll it in at the elbow and under the
    # innermost tertials so no raw seam shows on the underside.
    rows = []
    for j, (z, c, rx, ry) in enumerate(chart[:-2]):
        stop = 1.36 if j else 1.16
        outline = [skin(z, v) for v in np.linspace(0.015, stop, 11)]
        outline += [z * Z + (c - 0.67 * ry) * Y + 0.43 * rx * sX, z * Z + c * Y + 0.023 * rx * sX]
        rows.append(outline)
    _loft(rows, "bark" if pel else "slate")
    # Long upper tail coverts conceal the end of the mantle, tucked
    # between the two rows of primaries. Taper to the paired tips.
    for i in range(5):
        u = 0.05 + i * 0.135
        z0 = -50 + 58 * i if pel else -20 + 25 * i
        z1 = 524 + 21 * i if pel else 274 + 20 * i
        lift = (11 if pel else 5) * (1.0 + 0.15 * i)

        def n(t):
            return normal(u + 0.12 * t)

        def upper(t):
            return skin(z0 * (1 - t) + z1 * t, u + 0.12 * t) + n(t) * lift * (1.25 * t - 0.35)

        _feather(
            upper,
            n,
            64 if pel else 34,
            7 if pel else 3,
            ["ash", "bark", "sepia"][i % 3] if pel else "ink",
            tip=None if pel else "snow",
            edge="dun" if pel else "slate",
            long=True,
        )
    # Measured root and tip *paths* for the main flight-feather
    # tracts. Their axes fan out from the wrist rather than the tail.
    if pel:
        layers = [
            # count, proximal and distal (start z, polar, end z, polar), width,
            # root-to-tip camber, colours, amount of overlap lift
            (8, (53, 1.07, 292, 1.55), (292, 0.57, 626, 1.21), 78, 8, ["ash", "bark", "sepia"], 9),
            (
                13,
                (-193, 0.78, -51, 1.46),
                (301, 0.48, 587, 0.92),
                67,
                8,
                ["sepia", "stone", "sepia"],
                16,
            ),
            (
                14,
                (-195, 0.55, -122, 1.22),
                (327, 0.24, 555, 0.68),
                63,
                8,
                ["umber", "sepia", "umber"],
                20,
            ),
            (
                12,
                (-189, 0.40, -158, 0.92),
                (253, 0.12, 486, 0.45),
                55,
                7,
                ["umber", "dun", "umber"],
                25,
            ),
            (
                11,
                (-187, 0.20, -109, 0.52),
                (201, 0.03, 433, 0.31),
                61,
                8,
                ["sepia", "umber", "dun"],
                29,
            ),
            (7, (-191, 0.04, -57, 0.24), (175, 0.02, 350, 0.13), 55, 7, ["sepia", "stone"], 29),
        ]
    else:
        layers = [
            (5, (48, 1.15, 272, 1.61), (148, 0.60, 361, 0.83), 33, 4, ["ink"], 4),
            (9, (-58, 0.91, 23, 1.48), (120, 0.51, 228, 1.07), 34, 4, ["slate", "ink"], 7),
            (
                9,
                (-68, 0.62, -18, 1.20),
                (112, 0.23, 215, 0.81),
                33,
                4,
                ["storm", "slate", "storm"],
                10,
            ),
            (8, (-70, 0.4, -35, 0.88), (93, 0.07, 194, 0.56), 30, 4, ["storm", "rain"], 12),
            (7, (-64, 0.15, -16, 0.54), (77, 0.02, 170, 0.32), 31, 4, ["rain", "rain", "mist"], 14),
            (5, (-67, 0.018, -6, 0.31), (64, 0.012, 145, 0.13), 30, 3, ["rain", "mist"], 14),
        ]
    for layer, (count, first, last, width, rise, colours, lift) in enumerate(layers):
        for j in range(count):
            a = j / (count - 1)
            z, v, z1, v1 = (1 - a) * np.array(first) + a * np.array(last)
            z1 += R.uniform(-0.09, 0.09) * width
            v1 += R.uniform(-0.032, 0.032)
            if 0 < layer < 4:
                v1 += 0.115 * sin(a * pi)
            h = lift + R.uniform(-0.32, 0.37) * rise

            def n(t):
                return normal((1 - t) * v + t * v1)

            def curve(t):
                r = (1 - t) * v + t * v1
                p = skin(z * (1 - t) + z1 * t, r)
                return p + n(t) * (-rise * (1 - t) ** 4 + h * (1 - (1 - t) ** 1.62))

            tint = R.choice(colours)
            edge = (
                ("dun" if layer == 0 else "oyster")
                if pel
                else ("slate" if not layer else "rain" if layer in (1, 2) else "mist")
            )
            shade = None
            tip = None
            if not pel and layer < 2:
                tip = ("snow" if layer == 0 else "ivory") if j > 0 else None
            if pel and layer in (1, 2, 3) and j % 3:
                shade = "sepia"
            _feather(
                curve,
                n,
                width * R.uniform(0.95, 1.07),
                rise,
                tint,
                edge=edge,
                shade=shade,
                tip=tip,
                long=layer < 3 or pel,
                lean=R.uniform(-0.32, 0.32),
            )


def _tail(side, pel):
    for j in range(5):
        x = (j + 0.5) / 5.0
        if pel:
            a = V(side * x * 54, 182, 310)
            b = V(side * x * 100, 61 + x * 8, 598 - 91 * x * x)
            col = ["bark", "ash"][j % 2]
        else:
            a = V(side * x * 29, 164, 135)
            b = V(side * x * 58, 107 + x * 11, 302 - 44 * x * x)
            col = ["ivory", "snow"][j % 2]
        _tuft(
            a,
            b,
            Y + X * (side * 0.41 * x),
            51 if pel else 27,
            8 if pel else 4,
            col,
            8 if pel else 4,
            long=True,
        )


GULL_COLLAR = [
    (193, -85, 54, 54),
    (227, -95, 68, 68),
    (256, -104, 70, 66),
    (287, -108, 65, 60),
    (312, -112, 58, 54),
    (333, -115, 53, 48),
    (359, -118, 47, 45),
    (380, -118, 40, 38),
]
PELICAN_COLLAR = [
    (330, -212, 127, 112),
    (395, -230, 112, 95),
    (447, -240, 86, 73),
    (479, -230, 76, 68),
    (509, -206, 72, 74),
    (550, -148, 74, 95),
    (594, -71, 75, 117),
    (637, -19, 82, 111),
    (691, -20, 88, 105),
    (740, -39, 89, 94),
    (778, -40, 78, 74),
]


def _breast(R, pel):
    # Wrap the forebreast around the underside of the keel. The angular
    # fan points down at the front, then sweeps back under each wing.
    profile = PELICAN_KEEL if pel else GULL_KEEL
    _rings(profile, 20, "bark" if pel else "linen", False)
    if pel:
        tiers = [
            (-346, -277, 2.42, 12),
            (-327, -222, 1.96, 13),
            (-287, -144, 1.50, 14),
            (-216, -83, 1.27, 11),
        ]
        colours = ["bark", "sepia", "sepia", "umber"]
        _rings(
            [(335, 182, 78, 35), (455, 149, 79, 42), (554, 97, 74, 25), (590, 77, 33, 10)],
            12,
            "bark",
            False,
        )
    else:
        tiers = [
            (-166, -119, 2.02, 9),
            (-149, -77, 1.70, 11),
            (-112, -43, 1.58, 12),
            (-67, 12, 1.26, 10),
        ]
        colours = ["linen", "ivory", "ivory"]
        _rings(
            [(116, 182, 55, 28), (217, 155, 47, 31), (280, 128, 37, 17), (306, 119, 14, 9)],
            12,
            "linen",
            False,
        )
    for z0, z1, extent, num in tiers:
        for j in range(num):
            angle = extent * ((2 * j + 1.0) / num - 1.0)
            tip = 0.72 * angle + R.uniform(-0.06, 0.06)
            end = z1 + R.uniform(-0.13, 0.13) * (z1 - z0)
            h = R.uniform(6.0, 8.0) if pel else R.uniform(3.0, 4.0)

            def n(t):
                a = (1 - t) * angle + t * tip
                return X * sin(a) - Y * cos(a)

            def curve(t):
                z = z0 * (1 - t) + end * t
                c, w, r = _sample(profile, z)
                out = n(t)
                return Z * z + Y * c + out * V(w, r, 0) + out * h * (1.85 * t - 0.65)

            _feather(curve, n, 44 if pel else 24, h, R.choice(colours), lean=R.uniform(-0.28, 0.28))


def _body(R, pel):
    _breast(R, pel)
    for side in m.BOTH:
        _tail(side, pel)
        _wing(R, side, pel)
    if not pel:
        _rings(GULL_COLLAR, 16, "ivory")
        # Broad breast scales below a narrow pearly throat, cream on the sides.
        chalk = ["ivory", "snow", "ivory"]
        _collar(
            R,
            GULL_COLLAR,
            [
                (279, 212, 1.95, 13, 0.56, 4, ["linen", "ivory"]),
                (304, 241, 2.0, 13, 0.42, 4, chalk),
                (329, 271, 2.35, 14, 0.36, 4, chalk),
                (349, 298, 2.78, 15, 0.32, 3, chalk),
                (368, 322, pi, 15, 0.18, 3, chalk),
            ],
        )
        for side in m.BOTH:
            for k in range(5):
                a = V(side * (60 + 3 * k), 280 - 18 * k, -124)
                b = V(side * (78 + 4 * k), 241 - 20 * k, -54 + k * 6)
                _tuft(a, b, side * X, 25, 3, R.choice(["ivory", "linen"]), 10)
    else:

        def nape(i, j):
            if i < 2:
                return "sepia"
            return "ivory" if j in (0, 1, 2, 13, 14, 15) else "cacao"

        _rings(PELICAN_COLLAR, 16, nape)

        def throat(angle):
            if abs(angle) < 1.12:
                return R.choice(["ivory", "linen", "wheat", "ivory"])
            return R.choice(["chestnut", "cacao", "chestnut"])

        _collar(
            R,
            PELICAN_COLLAR,
            [
                (466, 375, 1.92, 14, 0.47, 10, ["sepia", "dun"]),
                (501, 406, 2.38, 17, 0.38, 8, throat),
                (554, 454, 2.9, 17, 0.22, 8, throat),
                (619, 513, pi, 16, 0.20, 7, throat),
                (691, 577, pi, 18, 0.12, 8, throat),
                (754, 639, pi, 18, 0.23, 10, throat),
            ],
        )
        for s in m.BOTH:
            for j in range(7):
                a = V(s * (95 + 7 * j), 387 - 19 * j, -285 + 16 * j)
                b = V(s * (154 + 5 * j), 317 - 18 * j, -232 + 17 * j)
                _tuft(
                    a,
                    b,
                    s * X - 0.44 * Y - 0.38 * Z,
                    41,
                    7,
                    R.choice(["bark", "sepia", "umber"]),
                    23,
                )


# The hinge is buried in the round underside of each skull, not the bill.
GULL_SKULL = [
    (340, -121, 21, 28),
    (347, -125, 35, 42),
    (360, -127, 46, 54),
    (377, -129, 52, 59),
    (393, -128, 53, 59),
    (410, -125, 49, 55),
    (424, -122, 40, 45),
    (433, -121, 28, 32),
    (438, -120, 13, 16),
]
PELICAN_SKULL = [
    (703, -39, 54, 61),
    (726, -46, 81, 96),
    (753, -56, 99, 124),
    (788, -63, 105, 133),
    (817, -62, 101, 125),
    (849, -55, 89, 104),
    (871, -46, 68, 82),
    (885, -35, 41, 54),
    (889, -24, 21, 31),
]


def _eye(side, pel):
    # Double orbital bezel around a convex cornea, fine iris, central pupil.
    # One pore-white glint in the wet contour; a second, mobile one comes
    # from the PBR material in engine. Never emissive.
    if pel:
        center, r = V(side * 83, 802, -138), 1.81
    else:
        center, r = V(side * 42, 395, -162), 1.0
    axis = U(side * X - 0.64 * Z + 0.115 * Y)
    back = U(Z - axis * (Z @ axis))
    up = U(Y - axis * (Y @ axis))
    profile = [
        (-6.2, 15.2),
        (-1.5, 13.0),
        (0.75, 11.4),
        (1.1, 10.8),
        (1.3, 9.8),
        (1.75, 9.2),
        (2.5, 8.8),
        (3.6, 7.6),
        (4.2, 6.4),
        (5.7, 3.6),
        (6.0, 1.2),
    ]
    colours = (
        ["bark", "horn", "stone", "sepia", "ink", "cacao", "tea", "cacao", "coal", "coal"]
        if pel
        else ["linen", "cider", "honey", "maize", "cider", "ink", "tea", "honey", "coal", "coal"]
    )
    a, b, _ = m.axes(axis, Y)
    rays = [a * cos(j * tau / 14) + b * sin(j * tau / 14) for j in range(14)]
    _loft(
        [center + r * t * axis + r * w * np.array(rays) for t, w in profile],
        lambda i, j: colours[i],
    )
    sparkle = center + r * (5.23 * axis + 3.18 * up - 2.38 * back)
    m.turn(
        MAT["snow"],
        sparkle,
        axis,
        [(-0.7 * r, 1.4 * r), (0.56 * r, 1.46 * r), (0.96 * r, 0.69 * r)],
        7,
    )

    # Arched brow sweeps away from the bill. The stern overhang is
    # stronger on the pelican, quizzical with a softer break on the gull.
    def lid(u, v, t):
        return center + r * (u * back + v * up + t * axis)

    _tube(
        "wheat" if pel else "snow",
        [
            lid(-18, 4, -5),
            lid(-11, 10, -1),
            lid(-3, 13, 0),
            lid(5, 13, -0.5),
            lid(14, 10, -3),
            lid(24, 4, -7),
        ],
        r * np.array([1, 3.7, 4.2, 4.1, 4.1, 1.1]),
        6,
    )
    _tube(
        "horn" if pel else "ivory",
        [lid(-16, -5, -4), lid(-8, -11, -2), lid(1, -13, -1), lid(11, -10, -2), lid(22, -5, -5)],
        r * np.array([0.6, 2.7, 3.5, 3.8, 0.8]),
        6,
    )


def _gull_bill():
    # Sections (Z, mouth seam Y, half breadth, culmen height, jaw depth).
    table = [
        (-146, 375, 33, 8, 10),
        (-169, 376, 28, 13, 11),
        (-184, 379, 21, 18, 11),
        (-204, 381, 16, 15, 10),
        (-220, 379, 13, 16, 12),
        (-231, 374, 10, 15, 9),
        (-239, 367, 6, 12, 3),
        (-244, 363, 2, 6, 1),
        (-246, 362, 0.9, 1, 0.46),
    ]
    upper, lower = [], []
    for z, y, w, h, d in table:
        upper.append(
            [
                V(w * x, y + h * t, z)
                for x, t in [
                    (-1, 0.045),
                    (-0.99, 0.43),
                    (-0.73, 0.79),
                    (-0.38, 0.96),
                    (0, 1),
                    (0.38, 0.96),
                    (0.73, 0.79),
                    (0.99, 0.43),
                    (1, 0.045),
                    (0, -0.11),
                ]
            ]
        )
        lower.append(
            [
                V(w * x, y - d * t, z)
                for x, t in [
                    (-0.95, 0.10),
                    (-0.87, 0.55),
                    (-0.56, 0.91),
                    (0, 1),
                    (0.56, 0.91),
                    (0.87, 0.55),
                    (0.95, 0.10),
                    (0, -0.22),
                ]
            ]
        )
    _loft(upper, lambda i, j: "maize" if 2 <= j <= 5 else "honey")
    _loft(lower[:-1], lambda i, j: "rowan" if i in (4, 5) and j in (0, 1, 4, 5) else "honey")
    _rings([(z, y, w * 1.005, min(1.2, w * 0.29)) for z, y, w, h, d in table[:-1]], 8, "tea", False)
    for s in m.BOTH:
        # Elongated nostril in the boss of the cere, inset dark slit at its centre.
        a, b = V(s * 21, 386, -182), V(s * 14, 386, -211)
        _tuft(a, b, X * s - 0.21 * Z, 9, 2.35, "maize", 0.35)
        _tuft(
            a * 0.77 + b * 0.23 + X * s * 1.2,
            b * 0.87 + a * 0.13 + X * s * 1.4,
            X * s,
            4.5,
            1.55,
            "tea",
            0.27,
        )


def _cheek(R, s, profile, pel):
    # Inset barbs along a spherical surface rather than straight tufts
    # standing away from the cheek. The longest pass just behind the eye.
    for j in range(7):
        height = 847 - 13 * j if pel else 413 - 8 * j
        drop = (26 + 9 * j if pel else 13 + 2.5 * j) + R.uniform(-4, 4)
        start = 1.07 + 0.16 * (1 - abs(j - 3) / 3.0)
        end = (2.26 if pel else 2.31) + R.uniform(-0.17, 0.17) - 0.036 * j
        h = 6 if pel else 2.6

        def n(t):
            a = start * (1 - t) + end * t
            return s * X * sin(a) - Z * cos(a)

        def path(t):
            y = height - drop * t * t
            c, w, r = _sample(profile, y)
            return y * Y + c * Z + n(t) * (V(w, 0, r) + h * (1.84 * t - 0.52))

        _feather(
            path,
            n,
            42 if pel else 17,
            h,
            R.choice(["linen", "ivory"] if pel else ["snow", "ivory", "snow"]),
            long=True,
        )


def _gull_head(R):
    _rings(GULL_SKULL, 20, "snow")
    _gull_bill()
    for s in m.BOTH:
        _eye(s, False)
        _cheek(R, s, GULL_SKULL, False)
        a, b = V(33 * s, 371, -169), V(15 * s, 379, -199)
        _tuft(a, b, X * s - Z, 8, 2.7, "honey", 1.25)
        _tuft(a - Y, b - Y, X * s - Z, 2.7, 1.6, "tea", 2.45)
        for j in range(4):
            a = V(s * (6 + 8 * j), 428 - 6 * j, -151)
            b = V(s * (13 + 10 * j), 428 - 9 * j, -87)
            _tuft(a, b, Y + s * X * (0.1 + j * 0.4), 17, 3.75, "snow", 9)
    _tuft(V(1, 431, -141), V(-4, 440, -98), Y, 15, 2.7, "snow", 2)


def _pelican_bill():
    # Longitudinal tension in the gular sac pulls to the commissure at
    # either cheek and pleats at the tip. Stations: Z, gape, upper jaw
    # breadth, culmen, pouch drop, inflated half-width of the pouch.
    grid = [
        (-59, 786, 94, 23, 47, 87),
        (-113, 773, 96, 21, 90, 90),
        (-164, 746, 79, 34, 123, 87),
        (-203, 718, 64, 38, 164, 81),
        (-251, 678, 51, 37, 182, 78),
        (-312, 631, 42, 34, 171, 72),
        (-382, 575, 36, 31, 148, 61),
        (-464, 511, 33, 29, 113, 49),
        (-529, 459, 30, 27, 73, 35),
        (-586, 414, 25, 25, 37, 26),
        (-612, 394, 20, 21, 25, 19),
        (-624, 382, 12, 18, 12, 11),
    ]
    upper, jaw, pouch, seam = [], [], [], []
    for z, y, w, h, d, b in grid:
        upper.append(
            [
                V(x * w, y + t * h, z)
                for x, t in [
                    (-0.98, 0),
                    (-1, 0.20),
                    (-0.84, 0.59),
                    (-0.49, 0.80),
                    (-0.23, 0.95),
                    (0, 1),
                    (0.23, 0.95),
                    (0.49, 0.80),
                    (0.84, 0.59),
                    (1, 0.20),
                    (0.98, 0),
                    (0, -0.16),
                ]
            ]
        )
        seam.append(
            [
                V(x * w, y + t * h, z)
                for x, t in [
                    (-1.01, 0.04),
                    (-1.024, -0.1),
                    (0, -0.29),
                    (1.024, -0.1),
                    (1.01, 0.04),
                    (0, 0.12),
                ]
            ]
        )
        jaw.append(
            [
                V(x * w, y + t * h, z)
                for x, t in [
                    (-1.01, -0.07),
                    (-1.035, -0.32),
                    (-0.91, -0.63),
                    (-0.78, -0.73),
                    (0, -0.82),
                    (0.78, -0.73),
                    (0.91, -0.63),
                    (1.035, -0.32),
                    (1.01, -0.07),
                    (0, 0.025),
                ]
            ]
        )
        row = [V(-w * 0.75, y - 0.18 * h, z)]
        # Pinched root, elastic pleats, and a rounded keel rather than
        # an extruded triangle or a series of painted strokes.
        for j in range(17):
            a = pi * j / 16
            spread = (1 - 0.042 * (j % 2)) * cos(a)
            width = w * 0.85 + (b - w * 0.85) * min(1.0, 3.8 * sin(a))
            depth = 0.165 + 0.835 * sin(a) ** 0.93
            row.append(V(-spread * width, y - d * depth, z))
        row.append(V(w * 0.75, y - 0.18 * h, z))
        pouch.append(row)

    def upper_tint(i, j):
        if i < 2:
            return "horn"
        if j in (4, 5):
            return "ivory"
        return "pearl" if j in (2, 3, 6, 7) else "stone"

    def fold(i, j):
        if i == 0 or j in (0, 17, 18):
            return "tea"
        if j in (2, 4, 13, 15) and i > 1:
            return "saffron"
        return "ochre"

    _loft(upper, upper_tint)
    _loft(seam, "ink")
    _loft(jaw, lambda i, j: "horn" if i < 2 else "pearl" if j in (0, 7) else "stone")
    _loft(pouch, fold)
    # The nail turns *back* underneath the bill and narrows to its barb.
    hook = [
        (416, -597, 10, 7),
        (401, -611, 16, 13),
        (382, -624, 15, 13),
        (362, -630, 11, 9),
        (345, -628, 7, 6),
        (333, -621, 4, 4),
        (327, -614, 1, 1),
    ]
    _rings(hook, 10, lambda i, j: "ochre" if j in (3, 4, 5, 6) else "saffron")
    # The bare lores are a saddle wrapping across both cheek plates.
    _rings(
        [
            (-73, 782, 93, 19),
            (-109, 788, 102, 30),
            (-140, 789, 89, 31),
            (-171, 779, 69, 29),
            (-195, 765, 54, 25),
            (-222, 729, 41, 15),
        ],
        16,
        "horn",
        False,
    )
    for s in m.BOTH:
        a = V(s * 97, 784, -59)
        b = V(s * 52, 703, -246)
        _tuft(a, b, s * X - 0.42 * Z, 51, 11, "horn", 11, edge="stone", long=True)
        # The wrinkles in the pouch converge at either end instead of
        # parallel stripes. Push each spline into the fold at its ends.
        for k in range(3):
            path = []
            for j, (z, y, w, h, d, b) in enumerate(grid[2:-1]):
                t = j / 8.0
                band = 0.27 + (0.17 * k + 0.04) * sin(pi * t) + 0.10 * t
                x = b * (1.0 - 0.48 * (band - 0.27) ** 2) - 3.5 * (1 - 4 * t * (1 - t))
                path.append(V(s * x, y - d * band, z))
            _tube(
                "saffron" if k != 1 else "ochre",
                path,
                [0.8, 2.0, 2.8, 3.0, 3.2, 3.0, 2.4, 2.0, 0.8],
                4,
            )


def _pelican_head(R):
    def hood(i, j):
        if i < 4 and 6 <= j <= 13:
            return "chestnut"
        return "ivory" if i > 1 else "linen"

    _rings(PELICAN_SKULL, 20, hood)
    _pelican_bill()
    for s in m.BOTH:
        _eye(s, True)
        # Chestnut hackles continue from the rounded skull onto the nape.
        for j in range(7):
            a = V(s * (7 + j * 10), 849 - 4 * j, 25 - 3 * j)
            b = V(s * (10 + j * 12), 749 - 9 * j, 77 - 1.41 * j * j)
            _tuft(
                a, b, Z + s * 0.23 * j * X, 38, 8, R.choice(["clove", "chestnut", "chestnut"]), 20
            )
        _cheek(R, s, PELICAN_SKULL, True)
        # Combed narrow plumes over the eye. Warm forelock lifts to cream.
        for j in range(7):
            a = V(s * (5 + 9 * j), 788 + j * 3, -187 + j * 3)
            b = V(s * (9 + 12 * j), 893 - 1.65 * j * j, -68 + R.uniform(6, 50))
            out = U(Y - 0.91 * Z + s * X * (0.12 + 0.20 * j))
            _tuft(a, b, out, 30, 7, R.choice(["ivory", "wheat", "wheat"]), 33, long=True)
        for j in range(6):
            a = V(s * (6 + 11 * j), 857 - j * 4, -87)
            b = V(s * (11 + 12 * j), 897 - j * j * 3.2, 32 + j * 3)
            _tuft(a, b, Y + s * 0.25 * j * X, 35, 7, R.choice(["snow", "ivory"]), 17)


def _foot(R, s, pel):
    # Webbed feet are splayed slightly outward, with no built-in
    # stride. The front phalanges flatten onto the deck before the claw.
    skin, shadow, light, claw = (
        ("ash", "ink", "stone", "horn") if pel else ("shrimp", "cider", "coral", "horn")
    )
    scale = 2.04 if pel else 1.0
    x = 86 if pel else 46

    def toe(u, y, z):
        return V(
            s * (x + scale * (0.984 * u - 0.178 * z)), scale * y, scale * (0.178 * u + 0.984 * z)
        )

    ends = [(-39, -58), (0, -79), (40, -62), (12, 26)]
    for j, (x1, z1) in enumerate(ends):
        if j == 3 and not pel:
            x1, z1 = (7, 18)
        p = toe(0, 0, 0)
        d = toe(x1, 0, z1) - p
        right = U(np.cross(Y, d))
        rows = []
        for i, (t, r, h) in enumerate(
            [
                (-0.06, 7.0, 14.0),
                (0.28, 6.35, 11.8),
                (0.51, 5.3, 9.4),
                (0.58, 5.8, 10.4),
                (0.83, 4.7, 8.3),
                (0.95, 5.2, 9.1),
                (1, 3.4, 6.8),
            ]
        ):
            q = p + t * d + scale * h * 0.5 * Y
            rows.append(
                [
                    q + scale * (right * r * side + Y * h * 0.5 * lift)
                    for side, lift in [
                        (1, 0),
                        (0.50, 1),
                        (-0.5, 1),
                        (-1, 0),
                        (-0.73, -1),
                        (0.73, -1),
                    ]
                ]
            )
        _loft(rows, lambda i, k: light if i in (2, 4) and k == 1 else skin)
        # Wide conical claw worn dark at the turn.
        rows = []
        for dist, r, y in [(-3, 3, 5), (2, 4, 6), (6, 2.6, 4.2), (10, 0.78, 1.1)]:
            q = p + d + scale * (Y * y + U(d) * dist)
            rows.append(
                [
                    q + scale * r * (right * cos(tau * k / 6) + Y * sin(tau * k / 6))
                    for k in range(6)
                ]
            )
        _loft(rows, claw)
    for j in range(3 if pel else 2):
        v = np.array(ends[j], float)
        w = np.array(ends[j + 1], float)
        rows = []
        for t in (0.026, 0.25, 0.50, 0.75, 0.974):
            ray = v * (1 - t) + w * t
            outer = 0.98 - 0.16 * sin(t * pi)
            ridge = 0.7 * sin(3 * pi * t)
            rows.append(
                [
                    toe(f * ray[0], h, f * ray[1])
                    for f, h in [
                        (0.08, 2.0),
                        (0.18, 7.5),
                        (0.64 * outer, 4.3 + ridge),
                        (outer - 0.04, 3.7 + ridge * 0.45),
                        (outer, 2.4),
                        (0.91 * outer, 0.32),
                    ]
                ]
            )
        _loft(rows, lambda i, k: light if k == 3 else skin)
    ankle = toe(0, 0, 0)
    # Sloping tarso-metatarsus, scale bands and hock.
    if pel:
        profile = [
            (1.3, 0, 14),
            (9, 0, 23),
            (22, 1, 25),
            (32, 4, 20),
            (37, 6, 21),
            (42, 7, 17),
            (69, 13, 15),
            (91, 21, 16),
            (100, 24, 20),
            (109, 26, 20),
            (115, 27, 18),
            (145, 22, 15),
            (170, 20, 14),
        ]
    else:
        profile = [
            (1.3, 0, 8),
            (7, 0, 12),
            (13, 0, 11),
            (19, 1, 8),
            (23, 2, 8.3),
            (25, 2, 6.8),
            (55, 6, 5.8),
            (77, 9, 6.4),
            (85, 10, 9),
            (93, 10, 9.2),
            (99, 11, 7.5),
            (118, 10, 7.2),
            (144, 9, 6.5),
        ]
    _loft(
        [
            [
                ankle + y * Y + z * Z + r * (X * cos(i * tau / 9) + Z * sin(i * tau / 9))
                for i in range(9)
            ]
            for y, z, r in profile
        ],
        lambda i, j: shadow if i in (1, 4, 9) else skin,
    )
    for y in [51, 64, 77, 88] if pel else [32, 45, 58, 71]:
        z, r = _sample(profile, y)
        axis = U(Y + Z * (0.28 if pel else 0.12))
        m.turn(
            MAT[light],
            ankle + Y * y + Z * z,
            axis,
            [(-0.13 * r, 0.98 * r), (0, 1.08 * r), (0.18 * r, 0.97 * r)],
            7,
        )
    # The rotating leg has feathered trousers; the top stays in the body.
    cuff = (
        [
            (100, 26, 13, 18),
            (115, 23, 25, 27),
            (136, 21, 34, 38),
            (166, 16, 38, 45),
            (191, 10, 29, 36),
        ]
        if pel
        else [
            (99, 11, 9, 10),
            (111, 11, 16, 17),
            (129, 10, 20, 21),
            (146, 9, 22, 22),
            (161, 7, 16, 19),
        ]
    )
    _loft(
        [
            [
                ankle + y * Y + (z - rz * cos(i * tau / 10)) * Z + rx * sin(i * tau / 10) * X
                for i in range(10)
            ]
            for y, z, rx, rz in cuff
        ],
        "sepia" if pel else "linen",
    )
    for j in range(8):
        n = Z * cos(j * tau / 8) + X * sin(j * tau / 8)
        a = ankle + (155 * Y + 19 * Z + 33 * n if pel else 137 * Y + 8 * Z + 18 * n)
        b = ankle + (100 * Y + 26 * Z + 23 * n if pel else 99 * Y + 11 * Z + 13 * n)
        _tuft(
            a,
            b + R.uniform(-5, 5) * Y,
            n,
            30 if pel else 19,
            5 if pel else 3,
            R.choice(["umber", "stone"] if pel else ["ivory", "linen"]),
            5,
        )


def generate(species, part):
    """Append a part in bind position. No reliance on generation order."""
    if species not in PIVOTS or part not in PIVOTS[species]:
        raise ValueError((species, part))
    rng = Random(SEED)
    before = {k: len(v) for k, v in m.pieces().items()}
    pel = species == "pelican"
    if part == "body":
        _body(rng, pel)
    elif part == "head":
        (_pelican_head if pel else _gull_head)(rng)
    else:
        _foot(rng, -1 if part == "left" else 1, pel)
    for key, batches in m.pieces().items():
        for tri in batches[before.get(key, 0) :]:
            tri *= 0.001
