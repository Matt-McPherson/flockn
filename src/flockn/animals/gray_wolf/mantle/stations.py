"""Flint's lofts and limb saddles. Stations in side-view (u,v), transverse mm."""

import numpy as np
from dog import at, port, uv

from flockn import anatomy as a

from .cage import Cage

# Stem: ventral tangent, dorsal tangent, widest part, half width. Cross sections
# change from a 55° neck opening to upright around the last thoracic vertebra.
STEM = [
    (99, 158, 166, 61, 131, 111, 140),
    (109, 166, 176, 65, 140, 118, 154),
    (119, 177, 187, 69, 149, 125, 167),
    (129, 186, 196, 73, 158, 131, 173),
    (137, 195, 204, 77, 166, 136, 172),
    # 5-9  cleave the deep brisket into the two moving upper arms
    (142, 207, 211, 81, 174, 141, 168),
    (151, 220, 219, 84, 185, 147, 164),
    (168, 235, 229, 86, 198, 151, 162),
    (191, 241, 239, 87, 211, 154, 159),
    (217, 244, 249, 87, 228, 156, 151),
    (230, 245, 259, 88, 242, 157, 147),
    (242, 245, 269, 89, 255, 158, 146),
    (255, 245, 280, 92, 267, 158, 146),
    (267, 244, 290, 95, 279, 158, 143),
    (279, 243, 302, 96, 291, 157, 138),
    (291, 240, 314, 95, 303, 155, 132),
    (303, 236, 326, 94, 315, 154, 126),
    (315, 230, 337, 94, 326, 152, 122),
    (327, 224, 347, 93, 336, 151, 124),
    (338, 219, 356, 93, 346, 150, 130),
    # 20-24  ascending flank to swept ham and pin bones
    (349, 215, 365, 93, 356, 149, 139),
    (364, 211, 377, 94, 372, 147, 148),
    (388, 210, 390, 95, 393, 145, 155),
    (413, 207, 404, 97, 413, 143, 151),
    (434, 194, 418, 99, 431, 142, 129),
    (442, 180, 428, 103, 442, 142, 103),
    (446, 168, 435, 108, 448, 141, 77),
    (449, 158, 441, 115, 450, 139, 54),
    (451, 150, 446, 123, 451, 137, 33),
    (451, 143, 450, 130, 452, 136, 17),
]

# Each first ring is a cutout in the stem. Inner webs wrap around a pocket
# behind the elbow / at the groin before turning down to follow the limb.
ARM = [
    [
        (144, 202, 54),
        (149, 189, 104),
        (158, 165, 148),
        (173, 170, 162),
        (192, 175, 167),
        (211, 182, 158),
        (227, 192, 135),
        (222, 220, 92),
        (216, 237, 52),
        (194, 238, 32),
        (172, 234, 30),
        (155, 219, 38),
    ],
    [
        (151, 214, 52),
        (151, 203, 92),
        (158, 184, 134),
        (174, 188, 156),
        (192, 193, 163),
        (209, 198, 153),
        (224, 207, 130),
        (221, 226, 88),
        (215, 238, 54),
        (195, 239, 34),
        (175, 236, 32),
        (159, 226, 39),
    ],
    [
        (157, 225, 51),
        (155, 215, 83),
        (161, 202, 119),
        (174, 205, 144),
        (192, 210, 150),
        (208, 214, 140),
        (220, 219, 117),
        (220, 231, 84),
        (214, 239, 55),
        (195, 241, 36),
        (176, 239, 33),
        (163, 232, 39),
    ],
    [
        (162, 233, 50),
        (158, 227, 78),
        (163, 219, 105),
        (175, 222, 127),
        (192, 225, 134),
        (207, 226, 124),
        (217, 228, 105),
        (219, 236, 81),
        (213, 242, 55),
        (196, 244, 37),
        (178, 243, 33),
        (167, 239, 40),
    ],
]
HAUNCH = [
    [
        (346, 209, 38),
        (347, 195, 81),
        (350, 171, 128),
        (369, 170, 149),
        (393, 170, 160),
        (417, 167, 155),
        (441, 161, 117),
        (448, 178, 77),
        (442, 193, 39),
        (417, 207, 19),
        (390, 210, 14),
        (364, 211, 19),
    ],
    [
        (351, 214, 39),
        (351, 205, 79),
        (354, 189, 122),
        (370, 190, 149),
        (393, 191, 163),
        (418, 186, 155),
        (443, 179, 121),
        (449, 190, 81),
        (443, 202, 40),
        (418, 211, 19),
        (390, 213, 15),
        (365, 215, 22),
    ],
    [
        (356, 222, 42),
        (355, 216, 79),
        (360, 208, 119),
        (374, 209, 146),
        (395, 211, 158),
        (419, 206, 149),
        (444, 199, 120),
        (449, 205, 81),
        (443, 213, 42),
        (419, 218, 21),
        (391, 221, 17),
        (368, 222, 24),
    ],
    [
        (364, 234, 46),
        (361, 230, 80),
        (366, 225, 114),
        (381, 226, 139),
        (400, 227, 150),
        (420, 225, 140),
        (440, 219, 115),
        (446, 222, 81),
        (441, 227, 45),
        (422, 230, 26),
        (396, 232, 21),
        (376, 233, 29),
    ],
]

# v, cranial and caudal u, transverse center & radius (mm), lateral v tilt.
FORE = [
    (245, 160, 220, 77, 47, -9),
    (250, 161, 218, 77, 44, -4.5),
    (257, 162, 214, 77, 43, -2),
    (266, 163, 211, 77, 41, 0),
    (278, 164, 207, 76, 38, 0),
    (290, 165, 205, 75, 37, 0),
    (302, 165.5, 203, 74, 36, 0),
    (314, 166, 202, 73, 35, 0),
    (324, 166.5, 201, 73, 35, 0),
    (331, 167, 201, 73, 36, 0),
    (337, 167, 201, 74, 37, 0),
    (342, 166.5, 201, 74, 37, 0),
    (347, 166, 199.5, 74, 36, 0),
    (352, 165.5, 197, 74, 34, 0),
    (357, 165, 194, 74, 33, 0),
    (362, 164, 191, 74, 33, 0),
    (365.5, 163.5, 190, 74, 34, 0),
]
HIND = [
    (241, 365, 446, 82, 63, -3),
    (248, 369, 444, 83, 60, -1),
    (256, 374, 444, 84, 56, 0),
    (264, 380, 445, 85, 52, 0),
    (272, 388, 447, 86, 48, 0),
    (280, 397, 450, 87, 43, 0),
    (288, 408, 456, 87, 39, 0),
    (295, 417, 461, 87, 35, 0),
    (300, 422, 466, 86, 34, 0),
    (305, 427, 469, 86, 34, 0),
    (310, 431, 469, 85, 35, 0),
    (315, 435, 469, 85, 36, 0),
    (321, 438, 469, 84, 35, 0),
    (328, 440, 468, 84, 33, 0),
    (336, 441, 468, 84, 31, 0),
    (345, 441, 467, 84, 30, 0),
    (353, 440.5, 466, 83, 30, 0),
    (360, 439, 465, 83, 31, 0),
    (365, 438.5, 464, 83, 32, 0),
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
    rings = HAUNCH if rear else ARM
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
    # Limb influence travels with the cage, not by proximity across the armpit.
    cuff = [
        [0.23, 0.34, 0.37, 0.49, 0.53, 0.46, 0.32, 0.25, 0.20, 0.17, 0.18, 0.22],
        [0.42, 0.52, 0.56, 0.66, 0.70, 0.64, 0.51, 0.42, 0.34, 0.31, 0.33, 0.40],
        [0.66, 0.72, 0.74, 0.83, 0.85, 0.82, 0.73, 0.65, 0.57, 0.53, 0.56, 0.63],
        [0.88, 0.91, 0.92, 0.96, 0.96, 0.95, 0.92, 0.88, 0.83, 0.81, 0.83, 0.87],
    ]
    if rear:
        cuff[0] = [0.16, 0.20, 0.26, 0.37, 0.42, 0.42, 0.33, 0.27, 0.21, 0.13, 0.10, 0.13]
        cuff[1] = [0.37, 0.45, 0.51, 0.60, 0.65, 0.64, 0.55, 0.47, 0.40, 0.32, 0.31, 0.35]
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


def build(game):
    mesh = Cage()
    target = np.roll(port(game), len(port(game)) // 4, axis=0)
    center = target.mean(axis=0)
    rim = mesh.add(center + 1.026 * (target[:: len(target) // 16] - center))
    mesh.cut(rim, target)
    axial = [mesh.add(transverse(row)) for row in STEM]
    mesh.band(rim, axial[0])
    for i, row in enumerate(axial):
        # A little scapular slide and gluteal movement in the flank.
        bump = 0.31 * np.exp(-(((i - 6.8) / 2.6) ** 2)) + 0.28 * np.exp(-(((i - 22.4) / 2.6) ** 2))
        if bump > 0.018:
            for j in range(1, 7):
                w = bump * [0.31, 0.64, 0.96, 1.0, 0.58, 0.18][j - 1]
                mesh.limb[row[j]] = mesh.limb[row[-j]] = w
    for s in (1, -1):
        # Continue the paired hams toward the tail root.
        for i, points in enumerate(
            [
                [(446, 181, 29), (452, 172, 64), (450, 158, 97)],
                [(448, 169, 22), (453, 163, 51), (453, 153, 70)],
            ],
            25,
        ):
            for j, (u, v, x) in enumerate(points, 1):
                mesh.p[axial[i][j * s]] = at(u, v, x * s)
    for i in range(len(axial) - 1):
        skip = (1, 2, 13, 14) if 5 <= i < 9 or 20 <= i < 24 else ()
        mesh.band(axial[i], axial[i + 1], skip)
    for s in (1, -1):
        limb(mesh, axial, 5, False, s, game)
        limb(mesh, axial, 20, True, s, game)
    # Smooth rounded croup behind the independently moving brush.
    tip = mesh.add([at(452.5, 136)])[0]
    mesh.faces.extend([(i, j, tip) for i, j in zip(axial[-1], np.roll(axial[-1], -1))])
    return mesh.surface(game, refine)


def refine(p, game):
    x, u, v = uv(p)
    x = np.abs(x)
    wrist = (v > 330) & (v < 355) & (u > 189) & (u < 211)
    if game:
        axilla = (u > 151) & (u < 225) & (v > 217) & (v < 247)
        return wrist | axilla
    chest = (v < 215) & (u < 245) & (x > 65)
    inner = (v > 186) & (v < 256) & (x < 72) & ((u < 225) | (u > 337))
    return chest | wrist | inner
