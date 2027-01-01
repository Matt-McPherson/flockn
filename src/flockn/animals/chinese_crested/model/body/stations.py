"""Pip control lofts. Station coordinates use dog.at(side u, side v, transverse mm)."""

import numpy as np
from dog import S, at, port, uv

from flockn import anatomy as a

from .cage import Cage

# Sternum/belly, withers/back, point of greatest breadth, half breadth in mm.
# Cross sections turn from horizontal under the jaw to transverse at the ribs.
AXIAL = [
    (96.7, 142, 159, 141, 127, 141, 31.7),
    (97.6, 150, 162.5, 144, 130, 147, 32.1),
    (99.5, 162, 165, 146, 131, 155, 33.3),
    (104.5, 176, 168, 147, 132, 164, 36),
    (108, 186, 171, 148, 133, 173, 39),
    (108, 200, 174, 150, 135, 180, 42.5),
    (109, 220, 176, 151, 137, 185, 45),
    # fore saddle
    (113.5, 239, 179, 152.5, 139, 191, 48),
    (122, 254, 183, 154, 148, 197, 52),
    (135, 266, 188, 155.5, 158, 202, 55),
    (153, 272, 194, 157, 169, 208, 56.5),
    (173, 275, 202, 158.5, 183, 213, 54),
    # spring of ribs, floating ribs, tucked waist
    (184, 275.5, 208, 159.5, 194, 215, 53.5),
    (196, 274, 215, 161, 205, 215, 53.5),
    (208, 271, 222, 161.5, 216, 214, 53.5),
    (219, 267, 229, 162, 225, 213, 52.5),
    (231, 261.5, 238, 162, 235, 211, 51),
    (245, 254, 249, 161, 247, 208, 49),
    (257, 248.5, 260, 160, 259, 205, 46),
    (269, 243.5, 270, 159, 270, 202, 43.5),
    (282, 239, 281, 158, 282, 199, 40.5),
    (294, 236.5, 293, 157.5, 295, 196, 39.5),
    (305, 235.5, 303, 157, 306, 195, 39.5),
    (315, 236, 312, 157, 314, 195, 41.5),
    # haunch saddle
    (325, 238, 321, 157.5, 322, 194, 44),
    (342, 245, 332, 158.5, 336, 193, 47),
    (361, 250, 345, 160, 354, 193, 51),
    (379, 251, 359, 163, 372, 192, 51),
    (389, 239, 372, 167.5, 388, 194, 45),
    (391, 225, 381, 172, 398, 195, 36),
    (396, 215, 387, 175.5, 399, 194, 27),
    (399, 207, 393, 178.5, 400, 193, 18),
    (402, 201, 397, 180.5, 401, 191, 11.5),
    (405, 198, 402, 181, 404, 189.5, 9.3),
]

# Perimeter of each saddle, then two to three rings which turn skin around the
# axilla and groin. The non-planar inner arches are important during gait.
ARM = [
    [
        (117, 231, 20),
        (119, 221, 32),
        (124, 210, 44),
        (136, 220, 54),
        (150, 225, 58),
        (167, 227, 55),
        (179, 234, 48),
        (175, 249, 37),
        (171, 262, 22),
        (157, 264, 16),
        (142, 258, 15),
        (129, 249, 17),
    ],
    [
        (123, 246, 23),
        (121, 236, 34),
        (125, 225, 48),
        (136, 231, 56),
        (147, 236, 60),
        (164, 236, 56),
        (174, 241, 49),
        (175, 254, 38),
        (169, 263, 25),
        (157, 265, 20),
        (144, 260, 18),
        (131, 256, 19),
    ],
    [
        (130, 257, 25),
        (126, 250, 35),
        (129, 242, 48),
        (139, 247, 55),
        (149, 250, 58),
        (161, 249, 55),
        (169, 251, 49),
        (170, 260, 39),
        (166, 267, 27),
        (158, 268, 22),
        (146, 265, 21),
        (135, 262, 22),
    ],
    [
        (134, 265, 27),
        (131, 261, 36),
        (134, 258, 46),
        (141, 257, 52),
        (150, 259, 55),
        (160, 259, 53),
        (167, 260, 47),
        (169, 265, 38),
        (166, 271, 29),
        (159, 272, 24),
        (149, 270, 22),
        (139, 268, 23),
    ],
]
THIGH = [
    [
        (318, 232, 16),
        (317, 223, 28),
        (318, 211, 40),
        (335, 213, 49),
        (359, 215, 56),
        (380, 212, 55),
        (401, 212, 40),
        (405, 227, 28),
        (396, 234, 14),
        (380, 243, 8),
        (362, 242, 7),
        (342, 237, 11),
    ],
    [
        (325, 235, 17),
        (324, 230, 30),
        (325, 222, 42),
        (338, 226, 53),
        (360, 230, 59),
        (383, 226, 57),
        (402, 224, 44),
        (406, 234, 31),
        (398, 240, 17),
        (380, 246, 11),
        (362, 245, 9),
        (341, 240, 12),
    ],
    [
        (337, 244, 21),
        (332, 240, 32),
        (334, 237, 45),
        (346, 240, 55),
        (364, 244, 60),
        (385, 240, 57),
        (400, 238, 47),
        (404.5, 243, 34),
        (397, 249, 21),
        (381, 252, 14),
        (362, 252, 11),
        (346, 248, 14),
    ],
    [
        (344, 256, 24),
        (339, 253, 35),
        (342, 252, 46),
        (352, 254, 55),
        (368, 255, 59),
        (385, 253, 56),
        (398, 250, 48),
        (401, 253, 36),
        (394, 258, 24),
        (382, 262, 16),
        (365, 262, 14),
        (351, 259, 17),
    ],
]

# Distal section format: v, anterior edge u, posterior edge u, x-center mm,
# transverse radius mm, outer-minus-inner v tilt amplitude.
FORE = [
    (271, 134, 169, 37, 16.8, -4.8),
    (277, 135, 169, 37, 15.8, -3.2),
    (281, 136, 168, 37.3, 14.2, -1.6),
    (288, 136, 165.5, 37.8, 14, 0),
    (298, 136.5, 165.5, 38.5, 14.5, 0),
    (310, 138, 165.5, 38.8, 14.2, 0),
    (321, 140, 165, 38.8, 12.9, 0),
    (332, 141.5, 165, 38.3, 10.8, 0),
    (343, 143, 165, 37.7, 10, 0),
    (351, 143, 165, 37.3, 10.7, 0),
    (358, 143.8, 165, 37, 10.1, 0),
    (365, 144.6, 165, 37, 9.5, 0),
    (371, 145.5, 165, 37, 9.9, 0),
    (375, 145.5, 166, 37, 10.5, 0),
    (379, 145, 166.5, 37, 10.8, 0),
    (384, 144.5, 164.5, 37, 10.3, 0),
    (389, 144.2, 161.7, 37, 9.8, 0),
    (394, 143.5, 160.5, 37, 9.25, 0),
    (399, 142.7, 159.4, 37, 9, 0),
    (403, 142, 159, 37, 9, 0),
]
HIND = [
    (266, 342, 399, 38.2, 21, -2),
    (273, 345, 396, 39.2, 19.3, -1),
    (280, 349, 396.2, 40, 18.1, 0),
    (286, 352, 397, 40.5, 17.6, 0),
    (292, 358, 398, 41, 17.4, 0),
    (299, 366, 400, 41.7, 16.9, 0),
    (306, 372, 403.5, 42.1, 15.5, 0),
    (314, 380, 407.5, 42.4, 14.2, 0),
    (321, 388, 413, 42.5, 12.5, 0),
    (329, 396, 420, 42.3, 11.1, 0),
    (335, 402, 427, 41.6, 10.5, 0),
    (339, 406, 433, 41, 10.7, 0),
    (343, 409, 434, 40.6, 11.2, 0),
    (347, 411, 434, 40, 11.4, 0),
    (352, 413, 433.5, 39.8, 10.5, 0),
    (358, 415, 433, 39.5, 9.5, 0),
    (366, 417, 433, 39.6, 8.9, 0),
    (376, 418, 433, 39.8, 8.2, 0),
    (386, 418.8, 433, 40, 7.9, 0),
    (394, 418.8, 433, 40, 8, 0),
    (400, 418.6, 433.5, 40, 8.2, 0),
    (403, 418.2, 433.8, 40, 8.4, 0),
]

# Fine taper; u, v, radius. The dorsal flow from the croup continues into this tube.
TAIL = [
    (408, 189.1, 8.6),
    (412, 188.4, 8.15),
    (417, 187, 7.55),
    (423, 184.7, 7),
    (430, 181, 6.4),
    (437, 176.6, 5.95),
    (444, 171.2, 5.5),
    (451, 165, 5.15),
    (458, 157.7, 4.8),
    (464.2, 149.4, 4.5),
    (469.4, 140.4, 4.2),
    (473.4, 131.1, 3.95),
    (475.8, 122.1, 3.7),
    (476.8, 113.8, 3.4),
    (476.6, 106.5, 3.15),
    (475.3, 99.5, 2.9),
    (473.2, 92.9, 2.58),
    (470.6, 86.9, 2.22),
    (467.6, 81.8, 1.9),
    (464.5, 77.9, 1.55),
    (461.6, 75.2, 1.22),
    (459.3, 73.5, 0.81),
    (458.6, 73, 0.52),
]


def transverse(row):
    u, v, du, dv, lu, lv, r = row
    x, y = np.roll(a.ring(16), 4, axis=0).T
    center = at(lu, lv)
    return (
        center
        + np.outer(np.minimum(y, 0), center - at(u, v))
        + np.outer(np.maximum(y, 0), at(du, dv) - center)
        + np.outer(x, [r, 0, 0])
    )


def limb(mesh, axial, offset, rear, side, game):
    rings = THIGH if rear else ARM
    rows = HIND if rear else FORE
    base = len(mesh.faces)
    loop = np.array(
        [
            axial[offset + i][j * side]
            for i, j in [
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 3),
                (2, 3),
                (3, 3),
                (4, 3),
                (4, 2),
                (4, 1),
                (3, 1),
                (2, 1),
                (1, 1),
            ]
        ]
    )
    # Joint contribution on the control shell, before subdividing. The inner
    # arms never drag the adjacent sternum or opposite limb along with them.
    cuff = [
        [0.23, 0.38, 0.42, 0.57, 0.64, 0.55, 0.36, 0.33, 0.24, 0.22, 0.25, 0.28],
        [0.49, 0.61, 0.62, 0.73, 0.79, 0.74, 0.63, 0.54, 0.43, 0.40, 0.49, 0.53],
        [0.76, 0.83, 0.84, 0.89, 0.91, 0.88, 0.82, 0.77, 0.73, 0.68, 0.73, 0.77],
        [0.92, 0.95, 0.95, 0.98, 0.98, 0.97, 0.95, 0.94, 0.91, 0.90, 0.92, 0.93],
    ]
    if rear:
        cuff[0] = [0.18, 0.23, 0.27, 0.44, 0.56, 0.54, 0.42, 0.29, 0.21, 0.15, 0.15, 0.18]
        cuff[1] = [0.39, 0.50, 0.56, 0.68, 0.76, 0.73, 0.60, 0.52, 0.40, 0.38, 0.38, 0.42]
    for i, (u, v, x), w in zip(loop, rings[0], cuff[0]):
        mesh.p[i] = at(u, v, x * side)
        mesh.limb[i] = w
    for ring, weight in zip(rings[1:], cuff[1:]):
        nxt = mesh.add([at(u, v, x * side) for u, v, x in ring], weight)
        mesh.band(loop, nxt)
        loop = nxt
    for i, (v, u, end, cx, r, tilt) in enumerate(rows):
        angle = np.deg2rad(-120 - np.clip((i - len(rows) + 8) / 6, 0, 1) * 15)
        x, z = a.ring(12).T
        x, z = np.cos(angle) * x - np.sin(angle) * z, np.cos(angle) * z + np.sin(angle) * x
        nxt = mesh.add(at(u + (end - u) * (z + 1) / 2, v + tilt * x, (cx + r * x) * side), 1.0)
        mesh.band(loop, nxt)
        loop = nxt
    target = port(game, rear, side)
    k = np.arange(len(target)) - len(target) // 3
    target = target[(k if side == 1 else len(target) // 2 - k) % len(target)]
    center = target.mean(axis=0)
    rim = mesh.add(center + 1.19 * (target[:: len(target) // 6] - center), 1.0)
    mesh.reduce(loop, rim)
    mesh.cut(rim, target)
    if side < 0:
        mesh.faces[base:] = [f[::-1] for f in mesh.faces[base:]]


def tail(mesh, loop):
    path = np.array([at(u, v) for u, v, r in TAIL])
    up = a.unit(np.cross(np.gradient(path, axis=0), [1, 0, 0]))
    theta = np.deg2rad(np.arange(8) * 45 - 78.75)
    for i, (_, _, r) in enumerate(TAIL):
        points = path[i] + r * S * (
            np.outer(np.cos(theta), [1, 0, 0]) + np.outer(np.sin(theta), up[i])
        )
        nxt = mesh.add(points)
        if i == 0:
            mesh.reduce(loop, nxt)
        else:
            mesh.band(loop, nxt)
        loop = nxt
    tip = mesh.add([at(458.1, 72.65)])[0]
    mesh.faces.extend([(i, j, tip) for i, j in zip(loop, np.roll(loop, -1))])


def build(game):
    mesh = Cage()
    target = np.roll(port(game), len(port(game)) // 4, axis=0)
    center = target.mean(axis=0)
    rim = mesh.add(center + 1.047 * (target[:: len(target) // 12] - center))
    mesh.cut(rim, target)
    x, z = np.roll(a.ring(12), 3, axis=0).T
    neck = mesh.add(at(124.3 + 29.7 * z, 137.2, 31.4 * x))
    mesh.band(rim, neck)
    axial = [mesh.add(transverse(row)) for row in AXIAL]
    for i, row in enumerate(axial):
        # Shoulder blade and upper rump slide partially with the moving limb.
        bump = 0.34 * np.exp(-(((i - 8.8) / 2.8) ** 2)) + 0.31 * np.exp(-(((i - 26.4) / 2.5) ** 2))
        if bump > 0.018:
            for j in range(1, 7):
                w = bump * [0.31, 0.64, 0.91, 1.0, 0.57, 0.20][j - 1]
                mesh.limb[row[j]] = mesh.limb[row[-j]] = w
    # A cleft between the two heads of the semitendinosus below the tail.
    for s in (1, -1):
        for i, points in enumerate(
            [
                [(397, 224, 14), (402, 217, 25), (402, 206, 32)],
                [(398, 213, 10), (401, 209, 19), (401, 202, 24)],
            ],
            29,
        ):
            for j, (u, v, x) in enumerate(points, 1):
                mesh.p[axial[i][j * s]] = at(u, v, x * s)
    first = axial[0]
    for i in range(4):
        left = np.roll(neck, -3 * i)
        right = np.roll(first, -4 * i)
        mesh.faces.append((left[0], left[1], right[1], right[0]))
        if i < 2:
            mesh.faces.extend(
                [(left[1], left[2], right[2], right[1]), (left[2], right[3], right[2])]
            )
        else:
            mesh.faces.extend(
                [(left[1], right[2], right[1]), (left[1], left[2], right[3], right[2])]
            )
        mesh.faces.append((left[2], left[3], right[4], right[3]))
    for i in range(len(axial) - 1):
        skip = (1, 2, 13, 14) if 7 <= i < 11 or 24 <= i < 28 else ()
        mesh.band(axial[i], axial[i + 1], skip)
    for s in (1, -1):
        limb(mesh, axial, 7, False, s, game)
        limb(mesh, axial, 24, True, s, game)
    tail(mesh, axial[-1])
    return mesh.surface(game, refine)


def refine(p, game):
    x, u, v = uv(p)
    x = np.abs(x)
    if game:
        nape = (v < 164) & (u > 133) & (u < 176)
        folds = (u > 164) & (u < 181) & (v > 233) & (v < 265) & (x > 26)
        pad = (v > 375) & (v < 388) & (u > 161) & (u < 171)
        return nape | folds | pad
    nape = (v < 178) & (u < 180)
    axilla = (u < 188) & (v > 207) & (v < 270)
    saddle = (v < 258) & (v > 192) & (u > 306) & (u < 404)
    return nape | axilla | saddle
