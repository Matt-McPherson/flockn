"""Hand-shaped quad net for nuchal crest, trunk and legs; a single envelope.
Sculpting coordinates here are the 1250-wide profile grid, plus X in mm.
"""

import numpy as np

from flockn import anatomy as a

S = 3.82


def xyz(x, u, v):
    return np.stack(np.broadcast_arrays(x, (568 - v) * S, (u - 430) * S), axis=-1)


def uv(p):
    x, y, z = p.T
    return np.abs(x), z / S + 430, 568 - y / S


def bump(x):
    return np.exp(-x * x)


def hill(u, v, x, y, dx, dy, tilt=0):
    return bump((u - x) / dx) * bump((v - y - (u - x) * tilt) / dy)


# Dorsal and ventral rail U,V, breadth, prominence of the lower ribs.
RAILS = [
    (112, 64, 133, 94, 48, 0.87),
    (119, 40, 140, 126, 67, 0.87),
    (135, 38, 157, 131, 82, 0.9),
    (154, 42, 169, 134, 96, 0.91),
    (173, 46, 181, 149, 112, 0.95),
    (197, 55, 189, 169, 126, 0.96),
    (222, 69, 202, 195, 140, 0.98),
    (249, 87, 216, 219, 155, 1),
    (275, 106, 222, 239, 177, 1.03),
    (302, 126, 220, 262, 196, 1.08),
    (324, 139, 222, 290, 212, 1.09),
    (341, 139, 231, 308, 238, 1.02),
    (365, 147, 248, 325, 269, 0.97),  # 12: front leg fork
    (383, 157, 271, 332, 274, 0.98),
    (394, 166, 292, 337, 281, 1),
    (408, 173, 312, 337, 274, 1),
    (420, 175, 327, 334, 264, 1),  # 16
    (437, 175, 345, 334, 270, 0.99),
    (458, 174, 369, 335, 290, 1),
    (479, 171, 402, 334, 310, 1.02),
    (495, 167, 437, 331, 313, 1.02),
    (514, 162, 471, 322, 295, 1.02),
    (534, 156, 495, 311, 273, 0.98),
    (548, 152, 510, 303, 252, 0.93),
    (561, 151, 521, 294, 258, 0.9),  # 24: rear leg fork
    (583, 153, 535, 289, 286, 0.96),
    (604, 160, 557, 292, 298, 1),
    (624, 168, 587, 298, 296, 1),
    (641, 176, 613, 296, 264, 1),  # 28
    (652, 191, 633, 281, 210, 0.94),
    (658, 208, 640, 265, 131, 0.89),
    (658, 220, 649, 252, 61, 0.85),
    (657, 231, 653, 242, 22, 0.85),
]
# stations follow a half-section from spine to sternum; vary profile from
# narrow crest and throat to broad back, shelves at hip and tucked abdomen.
TRUNK = np.array(
    [
        (0, 0),
        (0.026, 0.31),
        (0.079, 0.548),
        (0.154, 0.737),
        (0.257, 0.90),
        (0.37, 0.983),
        (0.515, 1),
        (0.655, 0.965),
        (0.79, 0.85),
        (0.911, 0.63),
        (0.976, 0.34),
        (1, 0),
    ]
)
NECK = np.array(
    [
        (0, 0),
        (0.025, 0.28),
        (0.071, 0.506),
        (0.15, 0.719),
        (0.247, 0.90),
        (0.36, 0.98),
        (0.477, 1),
        (0.59, 0.985),
        (0.735, 0.884),
        (0.872, 0.68),
        (0.97, 0.38),
        (1, 0),
    ]
)

# Section V, centre U, half length U, lateral centre X and breadth X, roll
# of the section in V from lateral to medial side, slope at the olecranon.
FORE = [
    (307, 286, 46, 155, 130, 23, 8),
    (324, 289, 35, 150, 104, 13, 6),
    (338, 291, 29, 146, 92, 7, 3),
    (348, 291, 25, 146, 87, 1, 0),
    (365, 293, 21, 146, 74, 0, 0),
    (384, 295, 17.6, 146, 61, 0, 0),
    (400, 296, 16.8, 146, 55, 0, 0),
    (413, 294, 17.1, 147, 55, 0, 0),
    (422, 293, 18.3, 149, 62, 0, -2),
    (430, 293, 18.8, 150, 65, 0, -2),
    (439, 292, 16.6, 149, 59, 0, 0),
    (446, 292, 15, 147, 49, 0, 0),
    (453, 293, 12.3, 146, 41, 0, 0),
    (464, 294, 12.2, 146, 39, 0, 0),
    (487, 297, 12.4, 146, 39, 0, 0),
    (498, 298, 13.1, 146, 43, 0, 0),
    (506, 299, 15.9, 146, 51, 0, 0),
    (513, 300, 16.6, 146, 55, 0, 0),
    (520, 299, 16, 146, 50, 0, 0),
    (524, 297, 14.1, 146, 45, 0, 0),
    (528, 293, 12.3, 146, 40, 0, 0),
    (535, 288, 12.6, 146, 41, 0, 1),
    (541, 285, 15.2, 146, 49, 0, 3),
    (546, 284, 17.1, 146, 56, 0, 4),
    (550, 284, 16.8, 146, 58, 0, 4),
    (554, 284, 14, 146, 54, 0, 3),
]
HIND = [
    (289, 587, 61, 157, 141, 29, -5),
    (307, 588, 49, 157, 134, 14, -6),
    (320, 591, 40, 155, 123, 4, -4),
    (333, 595, 32, 154, 107, 0, -2),
    (345, 601, 28, 154, 97, 0, -2),
    (362, 609, 25, 154, 84, 0, 0),
    (378, 618, 21, 154, 70, 0, 0),
    (390, 624, 21.1, 154, 62, 0, -2),
    (396, 627, 21.8, 154, 68, 0, -4),
    (403, 628, 21.4, 154, 72, 0, -4),
    (412, 627, 18.6, 154, 65, 0, -2),
    (419, 626, 16.2, 154, 58, 0, -1),
    (425, 625, 15, 154, 52, 0, 0),
    (433, 624, 13.8, 154, 44, 0, 0),
    (447, 623, 13, 154, 42, 0, 0),
    (486, 620, 12.7, 154, 41, 0, 0),
    (499, 619, 13.2, 154, 45, 0, 0),
    (506, 618, 15.8, 154, 53, 0, 0),
    (514, 618, 17.6, 154, 55, 0, 0),
    (521, 617, 16, 154, 52, 0, 0),
    (525, 614, 14.4, 154, 46, 0, 0),
    (529, 611, 12.5, 154, 42, 0, 0),
    (535, 606, 12.7, 154, 42, 0, 1),
    (541, 603, 15.3, 154, 50, 0, 3),
    (546, 602, 16.9, 154, 56, 0, 4),
    (551, 602, 16.6, 154, 57, 0, 4),
    (554, 602, 14, 154, 53, 0, 3),
]


# Fork hand retopology. Specify offsets around the high crease of the elbow,
# descending pectoral and upper thigh instead of intersecting two lofts.
SADDLE = {
    9: [(197, 256, 208), (186, 239, 225), (157, 226, 239), (117, 221, 253), (65, 219, 262)],
    10: [(213, 253, 212), (201, 238, 227), (167, 224, 244), (116, 221, 266), (62, 223, 282)],
    11: [(235, 254, 219), (220, 239, 233), (182, 226, 251), (125, 224, 274), (64, 234, 298)],
    12: [(260, 259, 230), (245, 243, 243), (198, 234, 261), (131, 231, 283), (71, 244, 308)],
    13: [(273, 278, 234), None, None, None, (43, 267, 322)],
    14: [(278, 301, 238), None, None, None, (38, 290, 326)],
    15: [(273, 327, 242), None, None, None, (42, 309, 327)],
    16: [(263, 352, 245), (252, 345, 273), (227, 343, 294), (166, 341, 311), (73, 332, 329)],
    24: [(251, 528, 225), (222, 524, 242), (190, 524, 259), (146, 523, 277), (60, 519, 289)],
    25: [(283, 552, 223), None, None, None, (46, 536, 285)],
    26: [(298, 583, 228), None, None, None, (39, 559, 281)],
    27: [(296, 616, 235), None, None, None, (45, 589, 282)],
    28: [(270, 639, 233), (242, 646, 249), (194, 646, 266), (133, 635, 280), (68, 616, 289)],
    29: [(211, 653, 231), (188, 653, 246), (150, 650, 258), (111, 641, 270), (44, 634, 277)],
}
PROXIMAL = {
    12: [
        (265, 249, 262),
        (276, 267, 266),
        (289, 291, 273),
        (282, 315, 277),
        (257, 332, 281),
        (219, 331, 298),
        (165, 329, 318),
        (112, 325, 329),
        (83, 315, 333),
        (56, 304, 334),
        (42, 289, 334),
        (51, 271, 330),
        (79, 256, 322),
        (113, 243, 305),
        (165, 237, 288),
        (224, 239, 274),
    ],
    24: [
        (266, 542, 269),
        (287, 562, 264),
        (302, 586, 259),
        (291, 610, 257),
        (265, 635, 262),
        (213, 644, 275),
        (155, 643, 287),
        (110, 635, 297),
        (72, 621, 304),
        (46, 605, 306),
        (31, 582, 305),
        (40, 559, 306),
        (66, 540, 303),
        (105, 530, 300),
        (156, 526, 292),
        (210, 531, 280),
    ],
}


def cage(game=False):
    rows = []
    for i, (u, v, b, d, w, f) in enumerate(RAILS):
        t, r = a.mix(NECK, TRUNK, a.smooth(5, 14, i)).T
        bulge = 1 + (f - 1) * a.smooth(0.34, 0.84, t)
        x = w * r * bulge
        # Place the proximal leg loop in a slanted plane. Round out the point
        # of the shoulder; tighten the girth and flank at the rear of the loop.
        U = u + (b - u) * t
        V = v + (d - v) * t
        U -= bump((i - 12) / 2) * bump((t - 0.6) / 0.21) * 32
        U -= bump((i - 16) / 1.3) * bump((t - 0.58) / 0.24) * 19
        U += bump((i - 28) / 2.3) * bump((t - 0.5) / 0.31) * 14
        U -= bump((i - 24) / 1.7) * bump((t - 0.48) / 0.27) * 13
        x[10] *= 1 - 0.52 * (bump((i - 14) / 2.7) + bump((i - 26) / 2.7))
        x += 21 * bump((i - 23.4) / 1.2) * bump((t - 0.25) / 0.13)
        p = xyz(x, U, V)
        for j, control in enumerate(SADDLE.get(i, []), 6):
            if control:
                p[j] = xyz(*control)
        rows.extend(p)
        rows.extend(p[-2:0:-1] * [-1, 1, 1])
    faces = []

    def idx(i, j):
        return i * 22 + j % 22

    for i in range(len(RAILS) - 1):
        for j in range(-11, 11):
            if (12 <= i < 16 or 24 <= i < 28) and 6 <= abs(j + 0.5) < 10:
                continue
            faces.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    for i in [0, len(RAILS) - 1]:
        start = len(rows)
        c = np.mean(rows[i * 22 : i * 22 + 22], 0)
        rows.append(c)
        for j in range(0, 22, 2):
            f = [idx(i, j), idx(i, j + 1), idx(i, j + 2), start]
            faces.append(f if not i else f[::-1])
    for k, leg in [(12, FORE), (24, HIND)]:
        for s in [1, -1]:
            loop = (
                [idx(k + t, 6 * s) for t in range(4)]
                + [idx(k + 4, (6 + t) * s) for t in range(4)]
                + [idx(k + 4 - t, 10 * s) for t in range(4)]
                + [idx(k, (10 - t) * s) for t in range(4)]
            )
            phi = np.arange(-2, 14) * np.pi / 8
            h, q = np.cos(phi), np.sin(phi)
            for l, (v, u, d, x, r, roll, tilt) in enumerate(leg):
                # On the lower mesh drop noncritical extra rings first; keep
                # the carpal, tarsal, fetlock and coronet landmarks articulated.
                if game and l in ((4, 7, 15, 20, 24) if k == 12 else (4, 7, 13, 16, 22, 26)):
                    continue
                # Tendinous rear border is narrower than the cannon bone.
                tendon = a.smooth(431, 455, v) * a.smooth(509, 495, v)
                skin = 1 - tendon * (0.22 * bump((q - 0.29) / 0.32) + 0.06 * q)
                X = x + r * h * skin
                U = u + d * q
                V = v - h * roll + q * tilt
                if k == 12:
                    X += 14 * bump((v - 351) / 30) * bump((q + 0.42) / 0.34)
                    U += 4 * bump((v - 423) / 6) * bump((q - 1) / 0.25)
                else:
                    U += 6 * bump((v - 396) / 10) * bump((q - 1) / 0.34)
                if l == 0:
                    X, U, V = np.array(PROXIMAL[k]).T
                if l == 1:
                    V += 6 * bump((h + 1) / 0.47)
                    if k == 24:
                        V -= 4 * bump((h + 1) / 0.3)
                new = np.arange(16) + len(rows)
                rows.extend(xyz(s * X, U, V))
                for j in range(16):
                    g = (j + 1) % 16
                    f = [loop[j], loop[g], new[g], new[j]]
                    faces.append(f if s == 1 else f[::-1])
                loop = new
            ci = len(rows)
            rows.append(np.mean(rows[-16:], 0))
            for j in range(0, 16, 2):
                f = [loop[j], loop[j + 1], loop[(j + 2) % 16], ci]
                faces.append(f if s == 1 else f[::-1])
    p = np.array(rows)
    f = np.array(faces)
    used, n = np.unique(f.ravel(), return_inverse=True)
    return p[used], n.reshape(f.shape)


def subdiv(p, f):
    """One Catmull-Clark split, retaining shared branch joints."""
    spans = np.stack((f, np.roll(f, -1, 1)), -1).reshape(-1, 2)
    edges, ids, n = np.unique(
        np.sort(spans, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    assert np.all(n == 2)
    centres = p[f].mean(1)
    mid = p[edges].mean(1)
    mix = np.zeros_like(mid)
    np.add.at(mix, ids, np.repeat(centres, 4, axis=0))
    val = np.bincount(f.ravel())[:, None]
    acc = np.zeros_like(p)
    np.add.at(acc, f.ravel(), np.repeat(centres, 4, axis=0))
    np.add.at(acc, edges.ravel(), np.repeat(mid * 2, 2, axis=0))
    vertices = np.concatenate([(acc / val + (val - 3) * p) / val, 0.5 * mid + 0.25 * mix, centres])
    e = ids.reshape(-1, 4) + len(p)
    c = np.arange(len(f))[:, None] + len(p) + len(edges)
    faces = np.stack([f, e, np.broadcast_to(c, f.shape), np.roll(e, 1, 1)], -1).reshape(-1, 4)
    return vertices, faces


def coat(p):
    x, u, v = uv(p)
    side = a.smooth(0, 100, x)
    # Rich bay, sooty dorsal shading, burnished sides, lighter flanks.
    pigment = (
        0.45 * bump((v - 251) / 81)
        + 0.14 * bump((u - 567) / 60)
        + 0.2 * bump((v - 129) / 90)
        + 0.065 * np.cos(0.11 * u + 0.04 * v) * np.cos(0.14 * v)
        - 0.40 * a.smooth(265, 335, v) * (1 - side)
    )
    c = a.grad(pigment, -0.35, "421e12", 0, "662e18", 0.45, "8e4422", 0.76, "a35b32", 1, "ac6836")
    edge = 371 + 9 * np.sin(u * 0.13) + 4 * np.sin(u * 0.26) + (u > 475) * (-12) + 12 * (1 - side)
    soot = a.grad(
        v - edge,
        -30,
        "5f2e16",
        5,
        "422419",
        30,
        "281e1b",
        65,
        "211d1d",
        110,
        "262224",
        155,
        "1e1a18",
    )
    t = a.smooth(-37, 12, v - edge)
    c = a.mix(c, soot, t)
    return c


def sculpt(p):
    x, u, v = uv(p)
    s = np.sign(p[:, 0])
    h = lambda *r: hill(u, v, *r)
    # Splenius, brachiocephalic strap and jugular groove; shoulder shelf,
    # triceps and point of shoulder. Distances are signed lateral relief mm.
    d = 12 * h(213, 100, 66, 24, 0.58) - 8 * h(217, 130, 59, 15, 0.90)
    d += 9 * h(219, 152, 54, 19, 1.21) - 6 * h(226, 174, 49, 8, 1.57)
    d += 14 * h(274, 195, 47, 22, -1.18) - 14 * h(289, 197, 46, 13, -1.13)
    d += 12 * h(267, 219, 39, 17, -1.12) + 13 * h(311, 233, 50, 28, -0.87)
    d -= 10 * h(296, 246, 31, 13, -1.12)
    d += 19 * h(300, 283, 37, 24, -0.55) - 12 * h(331, 302, 11, 44, 0.6)
    d += 8 * h(360, 308, 56, 13, 0.1) - 7 * h(385, 306, 53, 10, 0.1)
    # Tuber coxae, gluteal fascia, quadriceps and long biceps channel.
    d += 20 * h(512, 181, 15, 26, 0.24) - 13 * h(510, 223, 11, 49, 0.72)
    d += 15 * h(568, 191, 51, 23, 0.66) - 10 * h(560, 213, 40, 16, 0.79)
    d += 14 * h(556, 253, 36, 35, 0.57) - 12 * h(603, 275, 27, 25, -1.35)
    d += 11 * h(631, 259, 24, 30, -1.56) - 10 * h(569, 305, 32, 10, 0.63)
    p[:, 0] += d * s * a.smooth(35, 189, x) * a.smooth(363, 310, v)
    # Straps at the base of the neck. The central pectoral raphe divides
    # two sloping planes, running into the hollow between the forearms.
    breast = h(236, 273, 33, 54)
    chest = breast * (5.4 * bump(x / 44) - 5.1 * bump((x - 129) / 58) + 3.4 * bump((x - 184) / 31))
    chest += 2.1 * bump((x - 102) / 27) * h(215, 227, 34, 56, 1)
    chest -= 2.6 * bump((x - 158) / 35) * h(229, 243, 24, 23, 0.2)
    p[:, 2] += S * chest
    # Broad paired scapular/triceps plane, pectoral and semitendinosus.
    b = 11 * h(246, 263, 18, 26, -0.96) - 9 * h(263, 283, 11, 34, -1.3)
    b += 16 * h(284, 304, 29, 17, 0.34) - 14 * h(296, 317, 30, 9, 0.22)
    b += 11 * h(315, 297, 16, 21, -1.1) - 13 * h(323, 277, 10, 28, -0.73)
    b += 9 * h(357, 297, 32, 11, 0.18) + 6 * h(358, 275, 40, 12, 0.06)
    b += 12 * h(539, 254, 12, 42, -0.1) - 8 * h(569, 246, 16, 52, -1.4)
    b += 10 * h(597, 264, 18, 38, -1.12) - 13 * h(610, 292, 21, 15, -1.42)
    b += 14 * h(578, 304, 31, 15, 0.44) - 11 * h(577, 318, 26, 10, 0.57)
    b -= 11 * h(517, 261, 12, 33, 0.82)
    p[:, 0] += s * b * a.smooth(102, 236, x)
    # Narrower caudal hock plane and a modest hamstring exit crease.
    p[:, 2] += S * (
        2.1 * h(637, 274, 19, 23) - 3.8 * h(638, 308, 22, 13) - 2.0 * h(624, 322, 16, 10)
    )
    p[:, 2] -= S * 2.6 * h(247, 264, 23, 17, -0.2)
    leg_tone = lower_detail(p)
    c = (
        coat(p)
        * (1 + np.clip((d + 0.9 * b) / 162, -0.145, 0.12) + leg_tone - 0.016 * chest)[:, None]
    )
    return c


def lower_detail(p):
    """Radius/ulna, hock, splint and pastern relief along the original net."""
    x, u, v = uv(p)
    s = np.sign(p[:, 0])
    fore = u < 465
    d = np.zeros(len(p))
    tone = np.zeros(len(p))
    for front, leg in [(True, FORE), (False, HIND)]:
        V, U, R, C, W = np.array(leg).T[:5]
        centre = np.interp(v, V, U)
        radius = np.interp(v, V, R)
        q = (u - centre) / radius
        side = (x - np.interp(v, V, C)) / np.interp(v, V, W)

        # Lateral extensor and medial splint taper into paired flexor cords.
        def ridge(a, b, z, r, drift=0):
            return bump((v - a) / b) * bump((q - z - (v - a) * drift) / r)

        if front:
            muscle = 7.8 * ridge(357, 38, -0.57, 0.26, 0.004) - 6.4 * ridge(
                354, 50, -0.14, 0.18, 0.002
            )
            muscle += 6.6 * ridge(357, 41, 0.16, 0.24, -0.001) - 6.3 * ridge(361, 35, 0.52, 0.17)
            muscle += 6.8 * ridge(396, 35, -0.39, 0.16, -0.005) - 3.6 * ridge(395, 32, 0.07, 0.16)
            joint = (
                7.4 * ridge(421, 10, -0.27, 0.43)
                - 4.1 * ridge(432, 4, -0.01, 0.5)
                + 6.2 * ridge(438, 6, -0.37, 0.41)
            )
            joint += 8.6 * ridge(425, 8, 0.72, 0.22) - 5.6 * ridge(441, 10, 0.39, 0.26)
            start = 438
        else:
            muscle = 9.2 * ridge(349, 29, -0.55, 0.24, 0.007) - 5.7 * ridge(
                357, 34, -0.19, 0.18, 0.007
            )
            muscle += 8.5 * ridge(364, 32, 0.15, 0.27, 0.009) - 8.0 * ridge(
                366, 27, 0.54, 0.19, 0.001
            )
            muscle += 6.3 * ridge(379, 30, 0.79, 0.18)
            joint = (
                8.5 * ridge(400, 9, -0.35, 0.46)
                - 5.3 * ridge(411, 5, -0.23, 0.55)
                + 6.6 * ridge(416, 7, -0.21, 0.43)
            )
            joint += 5.5 * ridge(396, 11, 0.71, 0.27) - 5.5 * ridge(411, 14, 0.5, 0.28)
            start = 419
        splint = a.smooth(start, start + 15, v) * a.smooth(513, 498, v)
        tendon = splint * (
            2.7 * bump((q + 0.48) / 0.22)
            - 3.3 * bump((q - 0.11) / 0.26)
            + 2.6 * bump((q - 0.69) / 0.2)
        )
        joint += (
            6.8 * ridge(511, 6, -0.21, 0.5)
            - 4.2 * ridge(523, 5, -0.37, 0.4)
            + 4.5 * ridge(519, 5, 0.59, 0.2)
        )
        joint += 3 * ridge(528, 8, 0.32, 0.24) - 2.6 * ridge(534, 8, 0.02, 0.17)
        mask = (fore == front) * a.smooth(300, 333, v) * a.smooth(554, 541, v)
        m = mask * (joint + muscle + tendon)
        d += m * a.smooth(-0.62, 0.42, side) * np.clip(1.28 - q**2, 0, 1)
        tone += mask * (
            0.12 * bump((q + 0.63) / 0.18) * a.smooth(367, 416, v) - 0.075 * bump((q - 0.45) / 0.22)
        )
        tone += m / 89
    p[:, 0] += d * s
    return tone


def body(game):
    p, f = cage(game)
    for _ in range(1 if game else 2):
        p, f = subdiv(p, f)
    c = sculpt(p)
    # Keep the primary wither landmark at the same 1640 mm in both LODs.
    x, u, v = uv(p)
    near = bump((u - 322.6) / 23) * bump(x / 145) * bump((v - 139) / 42)
    i = near.argmax()
    p[:, 1] += (1640 - p[i, 1]) * near / near[i]
    return a.surface(p, f[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), c)
