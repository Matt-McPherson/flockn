"""Flint's pinnae. Loft through oblique concha, folded lateral pouch,
recurved inner lip and broad nape. No separate interior shell or seam.
"""

import dog
import numpy as np
from scipy.interpolate import CubicSpline

from flockn import anatomy as a

# Horizontal levels in mm. Pairs are absolute right x, depth behind the
# pivot. Landmarks: 0 medial edge, 2 roll, 5 antihelix, 8 throat of bowl,
# 11 lateral ridge, 13 pocket, 16 outside edge, 20 back of the helix.
SECTIONS = {
    906: [
        (46, 1),
        (47, -4),
        (49, -7),
        (52, -9),
        (55, -10),
        (58, -10.5),
        (61, -10),
        (64, -9),
        (66, -8),
        (68, -7),
        (70, -6),
        (72, -5),
        (74, -3),
        (76, -1),
        (77, 1),
        (78, 3),
        (78.5, 6),
        (77, 9),
        (74, 12),
        (69, 14),
        (63, 15),
        (56, 14),
        (51, 11),
        (48, 7),
    ],
    914: [
        (35, -4),
        (37, -12),
        (41, -17),
        (46, -19),
        (51, -20),
        (57, -19.5),
        (62, -18),
        (67, -16),
        (71, -14),
        (74, -12),
        (77, -10),
        (80, -8),
        (84, -5),
        (88, -2),
        (91, 2),
        (93, 7),
        (94, 12),
        (92, 18),
        (87, 23),
        (80, 26),
        (70, 27),
        (55, 24),
        (44, 18),
        (38, 9),
    ],
    924: [
        (31, -10),
        (34, -20),
        (39, -25),
        (44, -27),
        (51, -27),
        (58, -26),
        (65, -24),
        (71, -21),
        (76, -17),
        (80, -13),
        (84, -10),
        (88, -9),
        (93, -7),
        (98, -4),
        (103, 2),
        (106, 7),
        (108, 15),
        (106, 22),
        (101, 29),
        (93, 33),
        (80, 35),
        (61, 32),
        (47, 23),
        (36, 8),
    ],
    934: [
        (30, -17),
        (33, -27),
        (38, -31),
        (43, -33),
        (52, -33),
        (61, -31),
        (68, -26),
        (75, -17),
        (80, -5),
        (85, -4),
        (90, -10),
        (95, -13),
        (100, -12),
        (105, -9),
        (109, -5),
        (114, 2),
        (118, 11),
        (117, 21),
        (112, 30),
        (101, 37),
        (85, 40),
        (62, 35),
        (44, 21),
        (34, 4),
    ],
    940: [
        (32, -20),
        (34, -29),
        (39, -33),
        (45, -34),
        (54, -33),
        (63, -30),
        (70, -22),
        (76, -7),
        (82, 8),
        (87, 9),
        (93, -4),
        (99, -11),
        (104, -10),
        (108, -6),
        (113, -4),
        (119, 1),
        (122, 11),
        (121, 21),
        (115, 31),
        (103, 38),
        (87, 41),
        (64, 35),
        (46, 19),
        (36, 1),
    ],
    948: [
        (35, -21),
        (37, -30),
        (41, -34),
        (47, -35),
        (55, -33),
        (64, -28),
        (70, -17),
        (76, -1),
        (84, 15),
        (91, 15),
        (98, 2),
        (103, -5),
        (108, -4),
        (111, 1),
        (116, -2),
        (122, 1),
        (125, 10),
        (124, 22),
        (117, 32),
        (104, 39),
        (87, 41),
        (67, 34),
        (49, 19),
        (39, 0),
    ],
    955: [
        (38, -23),
        (40, -31),
        (44, -34),
        (49, -35),
        (57, -33),
        (65, -28),
        (72, -16),
        (78, 1),
        (86, 14),
        (94, 16),
        (101, 5),
        (106, 0),
        (110, 2),
        (112, 9),
        (117, 1),
        (122, 2),
        (126, 12),
        (124, 23),
        (116, 33),
        (105, 39),
        (88, 40),
        (69, 32),
        (52, 17),
        (42, -2),
    ],
    961: [
        (41, -23),
        (43, -31),
        (47, -35),
        (52, -36),
        (59, -33),
        (67, -27),
        (74, -16),
        (80, 1),
        (88, 13),
        (96, 14),
        (103, 4),
        (108, -1),
        (112, 2),
        (112, 11),
        (118, 6),
        (123, 4),
        (126, 13),
        (124, 24),
        (116, 32),
        (105, 38),
        (89, 38),
        (71, 30),
        (55, 14),
        (45, -4),
    ],
    968: [
        (46, -24),
        (48, -32),
        (52, -35),
        (57, -35.5),
        (63, -32),
        (71, -25),
        (77, -14),
        (83, 1),
        (91, 11),
        (98, 12),
        (105, 3),
        (110, -3),
        (114, -2),
        (115, 6),
        (119, 6),
        (123, 4),
        (126, 13),
        (124, 23),
        (116, 31),
        (105, 36),
        (91, 35),
        (74, 27),
        (59, 11),
        (50, -5),
    ],
    977: [
        (52, -25),
        (54, -32),
        (58, -35),
        (63, -35),
        (68, -31),
        (75, -23),
        (81, -12),
        (87, 0),
        (94, 8),
        (101, 8),
        (108, 1),
        (112, -5),
        (115, -6),
        (118, -5),
        (121, -2),
        (124, 3),
        (126, 11),
        (123, 21),
        (116, 28),
        (106, 31),
        (93, 30),
        (77, 23),
        (63, 7),
        (55, -10),
    ],
    990: [
        (61, -26),
        (63, -32),
        (67, -35),
        (71, -34),
        (76, -30),
        (81, -22),
        (86, -12),
        (91, -3),
        (97, 2),
        (104, 2),
        (109, -3),
        (113, -9),
        (116, -11),
        (119, -10),
        (122, -7),
        (124, -2),
        (125, 5),
        (122, 13),
        (116, 19),
        (107, 22),
        (96, 21),
        (81, 14),
        (70, 2),
        (64, -11),
    ],
    1004: [
        (72, -28),
        (74, -33),
        (77, -36),
        (81, -35),
        (85, -31),
        (88, -25),
        (91, -18),
        (95, -12),
        (100, -8),
        (105, -8),
        (109, -11),
        (112, -15),
        (114, -17),
        (117, -17),
        (119, -15),
        (121, -12),
        (122, -7),
        (120, 0),
        (115, 6),
        (108, 10),
        (99, 11),
        (87, 6),
        (78, -6),
        (74, -17),
    ],
    1017: [
        (82, -30),
        (83, -34),
        (86, -37),
        (89, -36),
        (91, -33),
        (93, -29),
        (95, -25),
        (97, -22),
        (101, -20),
        (104, -20),
        (107, -21),
        (109, -24),
        (111, -25),
        (113, -25),
        (115, -24),
        (117, -21),
        (118, -17),
        (117, -12),
        (113, -7),
        (108, -4),
        (101, -3),
        (93, -6),
        (87, -12),
        (84, -21),
    ],
    1025: [
        (89, -31),
        (90, -35),
        (92, -37),
        (94, -37),
        (96, -36),
        (97, -34),
        (98, -32),
        (99, -30.5),
        (101, -29),
        (103, -29),
        (105, -29.5),
        (106.5, -30),
        (108, -30.5),
        (109.5, -30),
        (111, -29),
        (112, -27),
        (113, -24),
        (112, -20),
        (110, -16),
        (106, -14),
        (101, -13.5),
        (96, -15),
        (92, -20),
        (90, -26),
    ],
    1030: [
        (94, -31),
        (94.5, -33),
        (95.5, -35),
        (96.5, -36),
        (97.5, -36.2),
        (98.5, -36),
        (99.5, -35.5),
        (100.5, -35),
        (101.5, -34.5),
        (102.5, -34.2),
        (103.5, -34),
        (104.5, -33.7),
        (105.5, -33.3),
        (106.4, -32.6),
        (107, -31.8),
        (107.6, -30.7),
        (108, -29),
        (107.6, -27),
        (106, -25),
        (104, -24),
        (101, -23.6),
        (98, -24.3),
        (95.8, -26),
        (94.5, -28),
    ],
}
ROOT = (62.0, 902.0, 1.0)
TIP = (100.0, 1032.0, -32.0)


def _sections(v):
    # Angular sampling rounds the terminal arc about a true pole.
    levels = np.r_[ROOT[1], list(SECTIONS), TIP[1]]
    data = np.array([[ROOT[::2]] * 24, *SECTIONS.values(), [TIP[::2]] * 24])

    def angle(y):
        return np.arcsin((y - 967) / 65)

    return CubicSpline(angle(levels), data, bc_type="natural")(angle(v))


# Centripetal cross-section interpolation and adaptive diagonal choice
# adapted from the previous dog loft algorithm.
def _sample(rings, s):
    # Centripetal Catmull-Rom around each section keeps the pocket lips round.
    before, after = np.roll(rings, 1, 1), np.roll(rings, -1, 1)
    a0 = rings - before
    a1 = after - rings
    h0 = np.sqrt(np.linalg.norm(a0, axis=-1, keepdims=True))
    h1 = np.sqrt(np.linalg.norm(a1, axis=-1, keepdims=True))
    d = (a0 * (h1 / h0) + a1 * (h0 / h1)) / (h0 + h1)
    k = s.astype(int)
    t = (s - k)[None, :, None]
    return (
        rings[:, k] * ((1 - t) ** 2 * (1 + 2 * t))
        + after[:, k] * (t * t * (3 - 2 * t))
        + h1[:, k] * t * (1 - t) * ((1 - t) * d[:, k] - t * np.roll(d, -1, 1)[:, k])
    )


def _g(x):
    return np.exp(-x * x)


def _stitch(r, c):
    # Pick the shallower fold of the two possible diagonals in each quad.
    # This matters around the transition from the roll to the pouch.
    m, n = r.shape[:2]
    xyz = np.vstack((r.reshape(-1, 3), ROOT, TIP))
    colors = np.vstack((c.reshape(-1, 3), c[0].mean(0), c[-1].mean(0)))
    sections = np.arange(m - 1)[:, None, None, None] * n
    q = sections + np.array(a.bridge(0, n, n)).reshape(1, n, 2, 3)
    q = q.reshape(-1, 2, 3)[:, :, ::-1].copy()
    alt = q.copy()
    alt[:, 0, 0] = q[:, 1, 0]
    alt[:, 1, 2] = q[:, 0, 1]

    def quality(pair):
        p, b, d = np.moveaxis(xyz[pair], 2, 0)
        normal = np.cross(b - p, d - p)
        edges = ((p - b) ** 2 + (b - d) ** 2 + (d - p) ** 2).sum(axis=-1)
        area = np.linalg.norm(normal, axis=-1)
        first, second = a.unit(normal).transpose(1, 0, 2)
        return (first * second).sum(axis=-1) + 0.6 * (area / edges).min(axis=-1)

    swap = quality(alt) > quality(q)
    q[swap] = alt[swap]
    i = np.arange(n)
    j = (i + 1) % n
    start = np.stack((0 * i + m * n, i, j), axis=-1)
    end = np.stack((0 * i + m * n + 1, j + (m - 1) * n, i + (m - 1) * n), axis=-1)
    faces = np.vstack((q.reshape(-1, 3), start, end))
    xyz[:, 2] += dog.EAR[2]
    return a.surface(xyz, faces, colors)


def _relief(s, y, x, z):
    # White antihelix rolls over the canal, into a crescent with a lower
    # projection; the lateral ridge runs from the tragus up into the blade.
    d = y - 959
    roll = _g((s - 6.25) / 1.04) * _g((d - 1.6 + 0.6 * (s - 6) ** 2) / 7.4)
    arch = _g((s - 6.8) / 1.62) * _g((d - 14 + 0.9 * (s - 7) ** 2) / 5.4)
    lateral = _g((s - 10.82 + 0.026 * d) / 0.88) * _g((d - 5) / 25)
    tragus = _g((s - 11.4) / 1.76) * _g((d + 17) / 5.5)
    # Slightly turn in the medial margin and raise the rim above the lining.
    rim = _g((s - 2.6) / 1.12) * _g((d - 23) / 38)
    x += 3.6 * roll + 2.9 * arch - 1.95 * lateral + 1.1 * rim
    z -= 4 * roll + 3.8 * arch + 2.6 * lateral + 2.9 * tragus + 1.75 * rim
    # The folds where the muscle meets the nape run up towards the crest.
    q = y - 939 - 0.43 * (x - 76)
    z += _g((s - 20) / 3.9) * (_g(q / 4) - 0.8 * _g((q - 8) / 3.5) + 0.95 * _g((q - 14) / 4.7))
    return np.stack((x, y, z), -1)


def _color(s, y, x, z):
    # Warm agouti back fades to a darker hood, dark piping and umber binding.
    d = y - 959
    fleck = (
        np.sin(0.38 * x - 0.18 * y + 0.25 * z)
        + 0.65 * np.cos(0.67 * x + 0.13 * y - 0.25 * z)
        + 0.45 * np.cos(0.11 * x + 0.26 * y + 0.6 * z)
        + 0.29 * np.sin(2.2 * x - 1.7 * z + 0.6 * y)
    )
    c = a.grad(
        y + 3 * fleck,
        910,
        "877260",
        942,
        "a87d54",
        967,
        "be915e",
        981,
        "b88c5f",
        996,
        "8e6c4d",
        1016,
        "544032",
        1031,
        "382d27",
    )
    edge = a.grad(y, 930, "563a26", 956, "795231", 995, "37281c", 1020, "241d16", 1033, "382a20")
    bind = _g((s - 2) / 2.12) + _g((s - 14.8) / 2.3) * a.smooth(952, 1015, y)
    c = a.mix(c, edge, bind)
    # The deep channel hooks under the inner lining, which remains light.
    throat = 8.59 + 0.71 * np.tanh((d - 1) / 14) - 0.00065 * (d - 21) ** 2
    bowl = a.grad(
        y,
        923,
        "96775a",
        942,
        "5e4734",
        953,
        "30241d",
        968,
        "2e211b",
        989,
        "533a29",
        1003,
        "8d7565",
        1027,
        "64503b",
    )
    inner = (
        a.smooth(2.4, 4.7, s)
        * a.smooth(12, 9.5, s)
        * a.smooth(928, 945, y)
        * a.smooth(1028, 1018, y)
    )
    c = a.mix(c, bowl, inner)
    down = a.grad(
        y,
        924,
        "997555",
        942,
        "bca480",
        957,
        "ecd6b8",
        970,
        "d6c4b0",
        986,
        "e3d3bd",
        1007,
        "cebaa9",
        1023,
        "886d55",
    )
    plumeline = throat + 0.42 * np.sin(0.43 * d + 0.65 * s) + 0.3 * np.sin(0.29 * d + 0.9 * s)
    plume = a.smooth(2.9, 4.9, s) * a.smooth(plumeline + 0.2, plumeline - 1.55, s)
    plume *= a.smooth(929, 947, y) * a.smooth(1026, 1014, y)
    c = a.mix(c, down, plume)
    # Buff outer roll and a narrow dark pocket opening.
    band = a.grad(
        y,
        920,
        "916b4d",
        938,
        "caa478",
        947,
        "e4c7a5",
        965,
        "dcc2ab",
        980,
        "e4cdb1",
        1006,
        "b99c7d",
        1023,
        "674e38",
    )
    bandw = a.smooth(9.45, 11.15, s) * a.smooth(17, 13.5, s) * a.smooth(1024, 1004, y)
    c = a.mix(c, edge, 0.52 * _g((s - 16.2) / 1.65) * a.smooth(958, 987, y))
    c = a.mix(c, band, bandw)
    c = a.mix(c, a.rgb("483022"), _g((s - 13.08) / 0.86) * _g((y - 957 - 0.45 * (s - 13)) / 6.4))
    return np.clip(c * (1 + 0.038 * fleck[:, :, None]), 0, 1)


def pinna(game):
    y = np.array(
        [
            903,
            909,
            916,
            924,
            931,
            937,
            943,
            948,
            953,
            957,
            961,
            966,
            971,
            977,
            984,
            992,
            1000,
            1008,
            1015,
            1021,
            1025.5,
            1029,
            1031,
        ]
    )
    seg = np.array([1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1])
    if not game:
        y = np.interp(np.linspace(0, len(y) - 1, 53), np.arange(len(y)), y)
        seg = np.array([2, 2, 2, 2, 3, 3, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 3, 3])
    s = np.interp(np.arange(seg.sum()), np.r_[0, seg.cumsum()], np.arange(25))
    p = _sample(_sections(y), s)
    s, y = np.broadcast_arrays(s, y[:, None])
    r = _relief(s, y, p[:, :, 0], p[:, :, 1])
    return _stitch(r, _color(s, y, r[:, :, 0], r[:, :, 2]))
