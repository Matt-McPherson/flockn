"""Emberling. Authored in millimetres; Y up, -Z forward. Generated bind geometry."""

from math import cos, radians, sin

import numpy as np
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import join, mix, rgb, ring, shell, smooth, unit

X, Y, Z = np.eye(3)


def V(*args):
    return np.array(args, float)


SEED = 1739
PINE = "184249"
SIDE = [("L", -1), ("R", 1)]


def col(c):
    return rgb(c) if isinstance(c, str) else np.array(c)


def sweep(rows, n=9, axis=X):
    p = np.array([row[0] for row in rows])
    d = unit(np.gradient(p, axis=0))
    u = unit(axis - d * (d @ axis)[:, None])
    v = np.cross(d, u)
    a, b = ring(n).T
    hoops = [o + np.outer(a * w, U) + np.outer(b * h, W) for (o, w, h, _), U, W in zip(rows, u, v)]
    return shell(hoops, np.array([col(t) for *_, t in rows])[:, None, :])


def leaf(o, n, down, w, h, c, thick=5):
    # Three rings, tapering to a point swept in the direction of growth.
    n = unit(n)
    a = unit(np.cross(down, n))
    b = np.cross(n, a)
    p, q = ring(10).T
    profile = np.outer(p * (1 - 0.33 * q) * w, a) + np.outer((q + 0.11) * h, b)
    base = col(c)
    return shell(
        [
            o + profile * 0.77 - n * thick * 1.38,
            o + profile + n * thick * 0.24,
            o + profile * 0.77 + n * thick * 0.8,
            o + profile * 0.35 + n * thick,
        ],
        [
            np.tile(base * 0.58, (len(q), 1)),
            base * (0.79 + 0.24 * q[:, None]),
            base * (1.01 + 0.06 * q[:, None]),
            base * (1.06 - 0.09 * q[:, None]),
        ],
    )


# Fore-to-aft section stations: x, height, z, half-width, depth, dorsal tilt.
# A single continuous loft bends through the neck, ribs, hips and tail.
TABLE = np.array(
    [
        (0, 339, -242, 32, 33, 78),
        (0, 319, -225, 52, 51, 78),
        (0, 294, -210, 54, 55, 75),
        (0, 265, -194, 51, 54, 72),
        (0, 237, -187, 50, 55, 66),
        (0, 207, -176, 56, 60, 54),
        (0, 178, -157, 66, 68, 41),
        (0, 155, -129, 73, 74, 23),
        (0, 148, -89, 77, 76, 7),
        (0, 147, -45, 73, 72, -2),
        (0, 151, 0, 65, 62, -6),
        (0, 159, 45, 61, 55, -7),
        (0, 162, 89, 64, 58, 2),
        (0, 157, 134, 65, 58, 13),
        (0, 147, 176, 57, 54, 18),
        (0, 132, 220, 48, 48, 22),
        (-5, 113, 268, 43, 42, 21),
        (-14, 96, 315, 39, 37, 18),
        (-26, 81, 363, 35, 34, 15),
        (-41, 70, 412, 32, 30, 10),
        (-57, 61, 464, 28, 26, 5),
        (-78, 56, 516, 25, 23, 1),
        (-100, 56, 570, 22, 20, -3),
        (-120, 61, 627, 19, 17, -7),
        (-136, 74, 689, 16, 14, -13),
        (-145, 94, 750, 14, 12, -20),
        (-148, 118, 815, 12, 10, -20),
        (-145, 135, 878, 7, 6, -10),
        (-139, 134, 946, 2, 2, 5),
    ],
    float,
)
shape = PchipInterpolator(np.arange(len(TABLE)), TABLE, axis=0)


def station(k):
    x, y, z, w, h, tilt = shape(k)
    t = radians(tilt)
    dx, _, dz = shape.derivative()(k)[:3]
    u = unit(V(dz, 0, -dx))
    b = np.cross(u, Y)
    v = Y * cos(t) + b * sin(t)
    return V(x, y, z), u, v, w, h


def point(k, ang):
    o, u, v, w, h = station(k)
    return o + w * u * sin(ang) + h * v * cos(ang)


def core():
    # Sculpt the scutes into the same continuous rings as the spine. No overlapping shells.
    rings = []
    colors = []
    a, b = ring(32).T
    for i in range(29):
        profile = (
            [
                (0, 0.002, 0.73),
                (0.10, 0.021, 0.92),
                (0.55, 0.050, 0.99),
                (0.875, 0.055, 1.05),
                (0.94, 0.046, 1.04),
            ]
            if 1 <= i <= 24
            else [(0, 0, 1)]
        )
        for t, relief, shade in profile:
            k = i + t
            edge = smooth(-0.48, -0.64, b) * smooth(27, 24, k)
            arched = k + 0.33 * edge * (1 - abs(a)) * smooth(26, 24, k) * smooth(0, 1, k)
            curve = shape(arched)
            delta = shape.derivative()(arched)
            o = curve[:, :3]
            w, h, tilt = curve[:, 3:].T
            u = unit(np.column_stack((delta[:, 2], a * 0.0, -delta[:, 0])))
            angle = np.deg2rad(tilt)[:, None]
            v = Y * np.cos(angle) + np.cross(u, Y) * np.sin(angle)
            scale = 1 + relief * edge
            rings.append(o + u * (w * a * scale)[:, None] + v * (h * b * scale)[:, None])
            c = mix(col("19444a"), col("317372"), smooth(-0.68, 1, b))
            cream = col("ffda98") * (shade * (1.0 - 0.155 * abs(a)))[:, None]
            colors.append(mix(c, cream, edge))
    return shell(rings, colors)


def fins():
    # Swept crests rise along the neck and reduce to little fins on the tail.
    for k, h in [
        (1.6, 31),
        (2.65, 36),
        (3.75, 34),
        (4.9, 27),
        (6.35, 35),
        (8.5, 30),
        (10, 28),
        (11.5, 31),
        (13, 29),
        (14.35, 27),
        (15.7, 24),
        (17, 22),
        (18.3, 19),
        (19.6, 17),
        (21, 15),
        (22.4, 14),
        (23.8, 13),
        (25, 16),
    ]:
        o, u, v, _, d = station(k)
        along = np.cross(u, v)
        o += v * d * 0.87
        rows = [
            (o + h * (along * slide + v * high), max(1, h * rx), h * ry, color)
            for high, slide, rx, ry, color in [
                (-0.16, -0.03, 0.24, 0.63, "b34d25"),
                (0.27, 0, 0.26, 0.67, "cc4e19"),
                (0.63, 0.11, 0.19, 0.53, "ed681a"),
                (0.97, 0.42, 0.115, 0.31, "ff9425"),
                (1.17, 1, 0.018, 0.055, "ffbf4c"),
            ]
        ]
        yield k, sweep(rows, 7, u)


def brush():
    # Tail lance, a jade midrib with gold lobes on either side, vertical blade.
    pieces = []
    # Offset lobes with scallops and a pointed flame tip; give the fin a slight twist.
    ext = [
        (24.7, 2, 2),
        (25.06, 16, 10),
        (25.52, 32, 22),
        (25.93, 39, 30),
        (26.22, 41, 31),
        (26.27, 33, 25),
        (26.58, 40, 26),
        (26.95, 41, 20),
        (27.34, 34, 11),
        (27.71, 20, 6),
        (28.0, 0.8, 0.8),
    ]
    for s in (1, -1):
        loops = []
        colors = []
        for k, top, bot in ext:
            o, u, v, _, _ = station(k)
            r = top if s == 1 else bot
            a, b = ring(10).T
            v = unit(v + u * 0.23)
            u = unit(np.cross(v, np.cross(u, v)))
            center = o + v * s * r * 0.49
            loops.append(center + np.outer(a * min(r * 0.28, 5.0), u) + np.outer(b * r * 0.53, v))
            colors.append(mix(col("c44614"), col("ffb631"), 0.46 + 0.36 * s * b))
        pieces.append(shell(loops, colors))
    for s in (1, -1):
        rail = []
        for k, top, bot in ext:
            o, u, v, _, _ = station(k)
            r = top if s == 1 else bot
            v = unit(v + u * 0.23)
            rail.append((o + v * r * s, 2.3 if k < 28 else 0.4, 2.6 if k < 28 else 0.4, "24615d"))
        pieces.append(sweep(rail, 6, Y))
    return join(pieces)


def flanks():
    pieces = []
    rng = np.random.default_rng(SEED)
    for side in (-1, 1):
        for i in (2, 3, 4, 5, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23):
            for row, ang in enumerate((0.44, 0.9, 1.35)):
                if row == 2 and (i > 18 or i < 5):
                    continue
                k = i + (0.42 if row % 2 else 0.0) + rng.uniform(-0.13, 0.13)
                a = (ang + rng.uniform(-0.11, 0.11)) * side
                _, u, v, w, _ = station(k)
                n = u * sin(a) + v * cos(a)
                down = np.cross(u, v)
                scale = min(1.0, w / 48.0)
                tint = mix(col("1c4c51"), col("367772"), rng.uniform(0.35, 0.88) - 0.13 * row)
                pieces.append(
                    leaf(
                        point(k, a) - n * 1.9,
                        n,
                        down + v * 0.42,
                        scale * 13,
                        scale * 21,
                        tint,
                        3.65 * scale,
                    )
                )
    return join(pieces)


def limbs(hind):
    # Right-hand anatomy; return the mirrored left separately for rigging.
    if hind:
        leg = [
            (54, 20, 205, 113, 205, 151),
            (65, 39, 185, 81, 194, 172),
            (72, 50, 156, 65, 175, 186),
            (78, 53, 128, 66, 141, 187),
            (82, 49, 103, 79, 117, 186),
            (83, 39, 80, 104, 102, 193),
            (84, 32, 68, 134, 93, 212),
            (85, 27, 61, 157, 78, 222),
            (86, 24, 52, 168, 54, 226),
            (87, 26, 33, 164, 30, 224),
            (87, 25, 15, 163, 16, 217),
        ]
    else:
        leg = [
            (54, 21, 207, -145, 212, -105),
            (64, 39, 193, -164, 201, -87),
            (76, 46, 171, -171, 178, -69),
            (81, 45, 145, -168, 153, -64),
            (86, 39, 122, -151, 125, -59),
            (90, 32, 109, -133, 108, -50),
            (93, 30, 98, -125, 91, -48),
            (94, 31, 81, -136, 74, -59),
            (96, 30, 62, -151, 53, -86),
            (97, 27, 41, -157, 35, -102),
            (98, 26, 17, -163, 17, -106),
        ]
    x = leg[-1][0]
    z = 191 if hind else -134
    parts = {}
    skin = []
    tones = []
    curves = PchipInterpolator(np.arange(len(leg)), leg, axis=0)

    def section(t):
        cx, w, yl, zl, yr, zr = curves(t)
        return (
            V(cx, (yr + yl) * 0.5, (zr + zl) * 0.5),
            w * X,
            V(0, (yr - yl) * 0.5, (zr - zl) * 0.5),
        )

    a, b = ring(16).T
    palette = np.array(
        [
            col(c)
            for c in [
                "235252",
                "36756b",
                "286463",
                "1d5156",
                "1c4e53",
                "1d464e",
                "183841",
                "25555b",
                "296164",
                "19444a",
                "173840",
            ]
        ]
    )
    pigment = PchipInterpolator(np.arange(len(leg)), palette, axis=0)
    for t in np.arange(0, 10.1, 0.5):
        o, u, v = section(t)
        skin.append(o + np.outer(a, u) + np.outer(b, v))
        tones.append(pigment(t))
    parts["leg"] = shell(skin, np.array(tones)[:, None, :])
    # Overlapping jade shoulder scales with a brighter leading edge.
    badges = []
    for k, phi, tone in [
        (0.88, 2, "67b56a"),
        (1.33, -38, "76bc6e"),
        (1.44, 32, "70b473"),
        (1.91, -6, "76b871"),
        (1.84, 64, "4f936e"),
        (2.36, -47, "448e6a"),
        (2.5, 22, "468c70"),
        (2.93, -20, "3c8568"),
        (3.04, 49, "306f63"),
        (3.33, 7, "2c6762"),
        (3.48, -52, "275d60"),
        (6.84, 15, "2e6867"),
        (7.22, -24, "347674"),
        (7.61, 32, "2d6769"),
        (7.93, -3, "326e6b"),
        (8.3, -46, "245e60"),
        (8.61, 24, "285f60"),
    ]:
        a = radians(phi)

        def locate(t, a=a):
            o, u, v = section(t)
            return o + u * cos(a) + v * sin(a)

        o, u, v = section(k)
        down = unit(locate(k + 0.23) - locate(k - 0.23))
        across = v * cos(a) - u * sin(a)
        n = unit(np.cross(across, down))
        o = locate(k) - 1.9 * n
        size = (1.07 if hind else 1.0) * (0.62 if k > 5 else 1.0)
        badges.append(
            leaf(
                o,
                n,
                down + unit(across) * (0.52 if k < 5 else -0.19),
                15 * size,
                20 * size,
                tone,
                6.3 * size,
            )
        )
    parts["scales"] = join(badges)
    # Long wrists, wide pads, individual toes and small hooked claws.
    base = V(x, 0, z)
    toes = []
    talons = []
    a, b = ring(16).T
    toes.append(
        shell(
            [
                base + V(0, h, f) + np.outer(a * w, X) - np.outer(b * r, Z)
                for h, f, w, r in [
                    (0, -8, 28, 34),
                    (5, -9, 34, 40),
                    (15, -9, 36, 43),
                    (25, -8, 33, 40),
                    (35, -5, 27, 32),
                    (42, -2, 19, 21),
                ]
            ],
            np.array(
                [col(c) for c in ["102d34", "19373e", "234850", "25545b", "245758", "1e494c"]]
            )[:, None, :],
        )
    )
    for j in (-1, 0, 1):
        root = base + V(j * 27, 0, -38 + abs(j) * 8)
        axis = unit(-Z + 0.17 * j * X)
        toes.append(
            sweep(
                [
                    (root + axis * step + Y * h, w, r, c)
                    for step, h, w, r, c in [
                        (-23, 18, 13, 12, PINE),
                        (-6, 16.8, 16.5, 16.5, "306562"),
                        (5, 16, 17, 16, "295b61"),
                        (14, 14, 16, 14, "1d484e"),
                        (19, 12, 14, 12, "193842"),
                        (22, 12, 10, 9, "142d34"),
                    ]
                ],
                12,
            )
        )
        talons.append(
            sweep(
                [
                    (root + axis * step + Y * h, w, r, c)
                    for step, h, w, r, c in [
                        (15, 12, 8, 7, "957047"),
                        (19, 13, 11, 10, "dca45f"),
                        (24, 12, 10, 9, "ffdc9d"),
                        (31, 9, 7, 6, "ffe6b6"),
                        (37, 4.4, 3.5, 3, "ffdfaa"),
                        (40, 1, 0.55, 0.55, "ffca7c"),
                    ]
                ],
                10,
            )
        )
    pads = join(toes)
    pads[:, :, 1] = np.maximum(pads[:, :, 1], 0.03 * pads[:, :, 1])
    parts["paws"] = pads
    parts["claws"] = join(talons)
    return parts


SHOULDER = V(51, 198, -87)
ELBOW = V(159, 228, -102)
WRIST = V(272, 237, -180)
