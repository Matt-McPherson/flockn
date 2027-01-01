"""Wolf cranium, maxilla, cheek ruff and palate.

Ribs (i) run from the philtrum to the sloping collar. Each cubic control
curve crosses the right side from bridge/crown (t=0), through the lip
(t=6), to the palate/throat (t=10). u,v are profile pixels; x is mm.
"""

import dog
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import Delaunay, cKDTree

from flockn import anatomy as a

RIBS = [
    [
        (21.8, 99, 0),
        (22, 102, 0),
        (22, 106, 0),
        (22.1, 109, 0),
        (23, 111.5, 0),
        (24.5, 113.4, 0),
        (26.2, 114.5, 0),
        (27.6, 114, 0),
        (29, 112, 0),
        (31, 110.8, 0),
        (33, 110, 0),
    ],
    [
        (22.5, 98.4, 0),
        (21.9, 101, 6),
        (21.7, 105.4, 7),
        (22, 109, 8),
        (22.9, 111.5, 8),
        (24.5, 113.7, 8),
        (26.35, 115, 8),
        (27.65, 114.4, 7.7),
        (29, 112.4, 7.4),
        (31, 111.2, 6.5),
        (34, 109.5, 0),
    ],
    [
        (24, 97.7, 0),
        (23.2, 100.1, 12.5),
        (22.6, 104.8, 14.5),
        (22.6, 109.2, 16),
        (23, 112, 17),
        (24.5, 114.4, 17),
        (26.75, 115.8, 16.5),
        (28.15, 115.2, 16),
        (29.6, 113.4, 15),
        (31.6, 111.4, 12),
        (35.8, 108.9, 0),
    ],
    [
        (26, 96.5, 0),
        (25, 99.3, 18.2),
        (24.3, 104.7, 23),
        (24.3, 109.5, 25),
        (24.8, 112.7, 25.5),
        (26, 115, 25),
        (28.1, 116.5, 24),
        (29.7, 115.9, 23),
        (31.1, 114.1, 21.5),
        (33.6, 111.5, 17.5),
        (38, 108.4, 0),
    ],
    [
        (28.4, 95.1, 0),
        (27.7, 98.2, 20),
        (27.2, 104, 29),
        (27, 109, 33),
        (27.4, 113.2, 33.7),
        (28.8, 115.9, 32.8),
        (30.8, 117.35, 30),
        (32, 116.9, 28),
        (33.5, 114.6, 26.6),
        (36, 111.5, 21.4),
        (40.4, 108, 0),
    ],
    [
        (31.5, 93.1, 0),
        (31, 96.7, 22),
        (30.7, 102.6, 34),
        (30.4, 108.6, 39),
        (30.9, 113.1, 40),
        (32.1, 116.6, 38.2),
        (34, 118, 34),
        (35.1, 117.4, 31.8),
        (36, 114.9, 30),
        (38.2, 111.3, 22),
        (43, 107.5, 0),
    ],
    [
        (35.5, 90.8, 0),
        (35.1, 94.5, 22),
        (34.7, 101, 36),
        (34.7, 107.5, 42),
        (35.1, 112.7, 43),
        (36.1, 116.9, 41),
        (37.6, 118.3, 36.5),
        (38.4, 117.6, 33.8),
        (39, 114.8, 31.3),
        (41.6, 110.7, 21.9),
        (45.8, 107, 0),
    ],
    [
        (40, 88.4, 0),
        (40, 92.2, 21.7),
        (39.7, 99, 36.3),
        (39.7, 106.6, 43),
        (40, 112.5, 43.7),
        (40.7, 116.8, 41.5),
        (41.6, 118.35, 37.4),
        (42, 117.45, 34.8),
        (42.6, 114, 32),
        (45, 110, 22),
        (48.8, 106, 0),
    ],
    [
        (45, 85.8, 0),
        (45, 90, 22),
        (45, 97.5, 36.7),
        (45, 105.2, 42.8),
        (45, 111.6, 43.4),
        (45.4, 116, 41.5),
        (46, 117.6, 37.9),
        (46.3, 116.6, 35.6),
        (47, 113.5, 32.5),
        (48.6, 109.1, 22.2),
        (51.7, 105.1, 0),
    ],
    [
        (49.7, 82.7, 0),
        (49.7, 87, 22.3),
        (49.7, 95, 37.5),
        (49.7, 103.8, 43.1),
        (49.7, 110.5, 43.9),
        (49.7, 114.5, 42),
        (50, 116, 38.9),
        (50, 115, 36.5),
        (50.4, 112.1, 33.3),
        (52, 108, 22.5),
        (54.8, 104.3, 0),
    ],
    [
        (53.8, 78, 0),
        (53.8, 83, 23),
        (53.8, 91, 39),
        (53.8, 100, 44.1),
        (53.8, 107.8, 45.7),
        (53.8, 112.7, 43.5),
        (53.8, 114.1, 40.2),
        (53.8, 113.2, 37.7),
        (54, 110, 34.4),
        (55.5, 107.1, 23),
        (57.7, 103.6, 0),
    ],
    [
        (56.8, 70, 0),
        (56.8, 76.5, 26.4),
        (56.8, 85.3, 40.4),
        (56.8, 95.8, 46.2),
        (56.8, 104.3, 47.7),
        (56.8, 111, 45.6),
        (56.8, 112.8, 42.4),
        (56.8, 111.8, 39.1),
        (57, 108.9, 35.4),
        (58.5, 106.1, 23.4),
        (60.7, 103, 0),
    ],
    [
        (60, 63, 0),
        (60, 69.4, 31.1),
        (60, 79, 43),
        (60, 90, 50.1),
        (60, 100.5, 51.5),
        (60, 109.4, 48.5),
        (60, 111.4, 44.6),
        (60, 110.3, 41.6),
        (60, 107.9, 37.6),
        (61.4, 105, 24.8),
        (63.5, 102.7, 0),
    ],
    [
        (64, 57.6, 0),
        (64, 63.8, 37.1),
        (64, 73.5, 51.3),
        (64, 85.4, 57.6),
        (64, 97.5, 58),
        (64, 107.8, 53),
        (64, 110, 48.4),
        (64, 109, 44.6),
        (64, 107, 39.8),
        (64.7, 104.6, 26.3),
        (66.4, 102.95, 0),
    ],
    [
        (69.3, 52.9, 0),
        (69.3, 58.6, 43),
        (69.3, 68.3, 63),
        (69.3, 81.6, 70),
        (69.3, 94, 68),
        (69.3, 104, 61),
        (69.3, 109.4, 53.3),
        (69.3, 109, 47.9),
        (69, 107.3, 41.7),
        (68.4, 105.5, 27.5),
        (68.9, 104.2, 0),
    ],
    [
        (76, 47.8, 0),
        (76, 53.7, 49.3),
        (76, 64.8, 74),
        (76, 78, 84),
        (76, 90.6, 84.2),
        (75.8, 100, 75.5),
        (75, 107.4, 62),
        (74, 110.7, 51.1),
        (73, 110, 43),
        (71.6, 108.8, 27.8),
        (71.3, 107.6, 0),
    ],
    [
        (84, 43, 0),
        (84, 49.6, 56),
        (84, 61, 84),
        (84, 75.6, 97),
        (84, 89.4, 99),
        (83.2, 99.9, 90.7),
        (82, 107.8, 74.5),
        (80.5, 112.1, 58.9),
        (78.2, 114, 45.6),
        (76.3, 115.1, 26.3),
        (74.6, 115.5, 0),
    ],
    [
        (94, 39.6, 0),
        (94, 44.1, 62.2),
        (94, 55.8, 95),
        (94, 72.5, 107),
        (94, 88, 110),
        (93.8, 99, 103.6),
        (92, 108.9, 87),
        (89, 114.1, 66.5),
        (85.4, 117.5, 47.6),
        (81.2, 119, 26.5),
        (79.3, 119.6, 0),
    ],
    [
        (106, 38, 0),
        (106, 41.4, 63.8),
        (106, 53, 101),
        (106, 70.5, 115),
        (105.6, 87.8, 118),
        (104.4, 100.6, 111),
        (101.9, 110.8, 94),
        (97, 117.9, 73),
        (91.5, 122.5, 51.3),
        (86, 123.8, 28),
        (83.4, 124.7, 0),
    ],
    [
        (119, 40, 0),
        (119, 43.4, 62),
        (119, 54.2, 100),
        (118.4, 71.7, 118),
        (116.8, 89.1, 123.8),
        (113.8, 103.1, 119.8),
        (109.1, 115.4, 103),
        (102.6, 124.1, 81),
        (95.3, 129.1, 57.5),
        (88.5, 131.3, 31.1),
        (85.5, 132.1, 0),
    ],
    [
        (132.2, 44.4, 0),
        (132.2, 47.5, 56),
        (131, 58.6, 95),
        (129, 73.6, 117.5),
        (125.8, 90.8, 126.2),
        (121, 107.5, 126.1),
        (114, 121, 113.9),
        (105.9, 131, 91.6),
        (97.8, 137.2, 66.9),
        (90.5, 139.5, 35),
        (87.4, 139.9, 0),
    ],
    [
        (145, 50, 0),
        (144.3, 52.9, 49),
        (142.3, 60.8, 85.5),
        (139, 74.3, 111.6),
        (133.2, 90, 124.9),
        (125.3, 106.9, 129.1),
        (115.4, 122.6, 121.1),
        (105.7, 134, 102.7),
        (97.4, 141.7, 75),
        (91.5, 146, 39.4),
        (89.5, 147, 0),
    ],
    [
        (125 + 33 * np.cos(t), 105 - 48 * np.cos(t), 130 * np.sin(t))
        for t in np.linspace(0, np.pi, 11)
    ],
]


def splines():
    ribs = np.asarray(RIBS)
    # Ease into the tilted port across the broadest part of the cheek.
    # Interpolating in depth avoids a convex fold along the cut plane.
    for k in (19, 20, 21):
        d = (k - 18) / 4
        for j in range(2, 10):
            b = ribs[k, j]
            q = (1 - d) * ribs[18, j] + d * ribs[-1, j]
            b[:2] = a.mix(b[:2], q[:2], a.smooth(1, 5, j) * a.smooth(10, 7, j))
    mirror = np.array([1, 1, -1])
    ribs = np.concatenate([ribs[:, 2:0:-1] * mirror, ribs, ribs[:, -2:-4:-1] * mirror], axis=1)
    ribs = np.concatenate([ribs[2:0:-1] * mirror, ribs])
    return [
        RectBivariateSpline(np.arange(-2, len(RIBS)), np.arange(-2, 13), r)
        for r in ribs.transpose(2, 0, 1)
    ]


SURF = splines()
SOCKET = np.array([13.4, 2.34])
REACH = np.array([2.48, 1.37])


def gauss(d, r):
    return np.exp(-((d / r) ** 2))


def sample(uv):
    i, t = uv.T
    u, v, x = [s.ev(i, t) for s in SURF]
    x[(i == 0) | (t == 0) | (t == 10)] = 0.0
    taper = a.smooth(20.7, 16, i)
    # Foundation recessed into the nares; paired swellings over the canines.
    phil = gauss(x, 1.7) * a.smooth(3, 0, i) * a.smooth(2.6, 4, t) * a.smooth(7, 5.7, t)
    pad = gauss(i - 5.7, 2.4) * gauss(t - 3.9, 1.45)
    x += pad * (1.7 + 0.20 * np.cos(8.7 * t + 0.63 * i))
    u += 0.8 * phil - 0.78 * gauss(i - 2.4, 1.6) * gauss(t - 4, 1)
    # Recess the lateral foundation under the recurved alar wing.
    u += 1.31 * gauss(x - 22, 10) * gauss(v - 104.1, 3.4) * gauss(i - 3.0, 1.7)
    u -= 0.91 * gauss(x, 14) * gauss(v - 111, 2.0) * a.smooth(2, 0, i)
    v += 1.18 * gauss(i, 2.62) * gauss(t - 6.0, 1.48)
    # Temporal hollow, zygomatic arch, masseter, buckling at the lip corner.
    x += taper * (
        -3.0 * gauss(v - 70, 7.4) * gauss(u - 86, 11) + 3.3 * gauss(v - 88, 8) * gauss(u - 87, 12)
    )
    x += 2.0 * gauss(i - 13.5, 0.9) * gauss(t - 5.0, 0.58) - 2.4 * gauss(i - 13.8, 0.79) * gauss(
        t - 6.6, 0.88
    )
    # Sweeping brow mantle, high cheeks and two bands of the winter ruff.
    sweep = v - 0.54 * (u - 78.0)
    temple = gauss(sweep - 78, 4.8) - 0.47 * gauss(sweep - 85, 5.0)
    x += 4.85 * temple * gauss(u - 92, 21) * a.smooth(67, 81, u)
    x += 3.6 * gauss(v - 0.49 * (u - 80) - 98, 6.5) * gauss(u - 92, 24)
    x += 4.5 * gauss(v - 0.93 * (u - 97) - 68, 8.5) * gauss(u - 103, 16)
    x -= 3.4 * gauss(v - 0.90 * (u - 97) - 79, 7) * gauss(u - 102, 17)
    x[(i == 0) | (t == 0) | (t == 10)] = 0.0
    p = dog.at(u, v, x)
    return p, pigment(p, i, t, phil)


def pigment(p, i, t, phil):
    x, u, v = dog.uv(p)
    # Silver guard coat with a darker mask sweeping from the canthus,
    # pale inverted chevrons on the brows, ochre bridge, ivory cheeks.
    c = a.grad(
        v,
        35,
        "6a5c50",
        48,
        "70665f",
        68,
        "ded1bd",
        98,
        "e3d6c3",
        110,
        "dbcdbd",
        119,
        "bba892",
        135,
        "ad9476",
    )
    c = a.mix(c, a.rgb("a0866c"), 0.65 * gauss(u - 96, 19) * gauss(v - 113, 26))
    c = a.mix(c, a.rgb("f4eee1"), 0.44 * gauss(u - 64.0, 25) * gauss(v - 101.0, 9))
    bridge = a.smooth(37.0, 14.0, x + 0.38 * (v - 87)) * a.smooth(110, 95, v)
    c = a.mix(
        c,
        a.grad(
            v, 70, "776255", 82, "ab8864", 90, "b89976", 96, "a2876d", 101, "8c715e", 108, "644f44"
        ),
        bridge,
    )
    c = a.mix(c, a.rgb("796258"), 0.55 * gauss(x, 12) * gauss(u - 28, 9))
    c = a.mix(c, a.rgb("756357"), 0.65 * a.smooth(31, 21, u) * a.smooth(20, 10, x))
    c = a.mix(c, a.rgb("8b7360"), 0.52 * gauss(v - 101, 7) * a.smooth(34, 24, u))
    c = a.mix(
        c, a.rgb("2a2324"), a.smooth(99, 102, v) * a.smooth(29.5, 25.6, u) * a.smooth(110, 106, v)
    )
    c = a.mix(c, a.rgb("3d322d"), 0.88 * phil)
    shadow = v - 0.50 * (u - 70)
    mask = a.smooth(81, 74, shadow) * a.smooth(119, 98, u)
    mask = np.maximum(mask, a.smooth(75, 54, v))
    crown = a.grad(shadow, 42, "71685f", 61, "645d59", 70, "544d4c", 75, "393333", 80, "655a51")
    crown = a.mix(crown, a.rgb("998573"), 0.65 * gauss(x - 48, 14) * gauss(u - 70, 18))
    crown = a.mix(crown, a.rgb("494344"), 0.54 * gauss(x, 12) * gauss(v - 59, 22))
    c = a.mix(c, crown, mask)
    c = a.mix(c, a.rgb("524744"), 0.68 * gauss(x, 12) * a.smooth(86, 74, v))
    c = a.mix(c, a.rgb("e5cfac"), 0.83 * gauss(x - 31.0, 12) * gauss(v - 66.2, 6.8))
    c = a.mix(c, a.rgb("393130"), 0.52 * gauss(x - 39.0, 5.7) * gauss(v - 78, 7.4))
    c = a.mix(c, a.rgb("665446"), 0.78 * gauss(u - 66, 8) * gauss(v - 85.0, 4.9))
    c = a.mix(c, a.rgb("847566"), 0.78 * gauss(u - 75, 8) * gauss(v - 84.0, 5.5))
    # Tawny hair at the ear base and a dark parting aft of the cheek.
    c = a.mix(c, a.rgb("ad8861"), 0.87 * gauss(u - 107.0, 16) * gauss(v - 52.0, 19))
    c = a.mix(c, a.rgb("584b42"), 0.57 * gauss(v - 0.91 * (u - 100) - 79, 9) * gauss(u - 108, 16))
    c = a.mix(c, dog.collar(p), a.smooth(17.4, 22, i))
    # Dark lip rolls into palate. No coat shader on oral surfaces.
    m = a.smooth(16, 13.9, i)
    c = a.mix(
        c,
        a.grad(
            t,
            4.9,
            "c3b5a6",
            5.6,
            "78695e",
            6,
            "241d1d",
            6.55,
            "161113",
            7.35,
            "2e1e20",
            8.1,
            "251819",
            9.7,
            "130f11",
        ),
        m * a.smooth(4.6, 5.8, t),
    )
    return c


def rim(n):
    # Equalise polar sampling on the nonplanar orbital boundary.
    from .eyes import C, H, U

    phi = np.linspace(-np.pi, 3 * np.pi, 721)

    def point(th):
        return SOCKET + REACH * np.column_stack([np.cos(th), -np.sin(th)])

    p, _ = sample(point(phi))
    polar = np.unwrap(np.arctan2((p - C) @ H, (p - C) @ U))
    return point(np.interp(np.arange(n) * (2 * np.pi / n), polar, phi))


# Each mystacial follicle is locally remeshed in the same shell. Entries are
# parametric i,t and radius in millimetres; sparse long vibrissae are rooted here.
PAPILLAE = [
    (4.61, 2.44, 1.58),
    (5.44, 2.38, 1.83),
    (6.33, 2.38, 1.72),
    (7.15, 2.37, 1.54),
    (4.33, 2.98, 1.74),
    (5.12, 2.91, 2.11),
    (5.96, 2.91, 1.94),
    (6.8, 2.91, 1.88),
    (7.67, 2.89, 1.68),
    (4.61, 3.45, 1.83),
    (5.46, 3.49, 1.82),
    (6.27, 3.5, 2.08),
    (7.09, 3.49, 1.89),
    (7.97, 3.53, 1.63),
    (4.73, 4.02, 1.69),
    (5.58, 4.14, 1.79),
    (6.44, 4.19, 1.77),
    (7.31, 4.17, 1.58),
    (14.82, 4.32, 3.3),
    (16.03, 3.46, 2.8),
]


def detail(uv, game):
    groups = []
    for i, t, r in PAPILLAE:
        center = np.array([i, t])
        scales = [np.linalg.norm([s.ev(i, t, dx=j, dy=1 - j) for s in SURF]) for j in (1, 0)]
        rate = np.array(scales) / r
        uv = uv[np.linalg.norm((uv - center) * rate, axis=1) > (1.34 if game else 1.06)]
        ring = a.ring(6 if game else 10) / rate
        groups.extend(
            [center[None, :]]
            + [center + rad * ring for rad in ([0.76] if game else [0.29, 0.61, 1.01])]
        )
    return np.vstack([uv, *groups])


def sculpt(uv, p, c):
    i, t = uv.T
    for r, s, w in PAPILLAE:
        m = (abs(i - r) < 0.7) & (abs(t - s) < 0.6)
        q = sample(np.array([[r, s]]))[0][0]
        d = np.linalg.norm(p[m] - q, axis=1) / w
        lift = (1.2 if w > 2.5 else 0.53) * gauss(d, 0.75) - 0.62 * gauss(d, 0.27)
        p[m, 0] += lift
        c[m] = a.mix(
            a.mix(c[m], a.rgb("886e5b"), 0.61 * gauss(d, 0.76)),
            a.rgb("392d27"),
            0.84 * gauss(d, 0.36),
        )


def whiskers(game):
    pieces = []
    for k, length, angle in [
        (1, 38, 10),
        (3, 35, 15),
        (5, 51, 7),
        (7, 49, 3),
        (9, 32, -3),
        (11, 49, -1),
        (13, 43, -5),
        (15, 37, -6),
        (17, 35, -8),
    ]:
        i, t, r = PAPILLAE[k]
        q = sample(np.array([[i, t]]))[0][0]
        d = a.unit(np.array([0.62, 0.0, 0.83]))
        arc = np.array([6.0, 3.0, -3.0])
        rows = []
        for x in np.linspace(0, 1, 5 if game else 9):
            rad = 0.10 + 0.29 * (1 - x) ** 1.55
            p = q + d * length * x + 4 * x * (1.0 - x) * arc + [-1.8, angle * x - 5 * x * x, 0]
            rows.append((p, rad, rad, a.grad(x, 0, "44372f", 0.73, "857564", 1, "bca592")))
        pieces.append(a.tube(rows, [0.0, 1.0, 0.0], 3 if game else 5))
    return a.pair(a.join(pieces))


def skin(game, n):
    port = dog.port(game)
    np2 = len(port) // 2
    pts = []
    for i in np.linspace(0, 22, 45 if game else 111):
        t = np.linspace(0, 10, 21 if game else 51)
        if i == 22:
            t = np.linspace(0, 10, np2 + 1)
        elif i < 16:
            t = np.unique(
                np.r_[t, np.arange(5.25, 7.5, 0.5) if game else np.arange(5.1, 7.5, 0.2)].round(4)
            )
        if i == 0:
            t = t[1:-1]
        pts.extend((i, j) for j in t)
    uv = detail(np.array(pts), game)
    uv = np.vstack(
        [rim(n), uv[np.linalg.norm((uv - SOCKET) / REACH, axis=1) > 1 + (0.083 if game else 0.034)]]
    )
    f = Delaunay(uv).simplices
    f = f[f.max(axis=1) >= n]
    p, c = sample(uv)
    sculpt(uv[n:], p[n:], c[n:])
    edge = uv[:, 0] == 22
    p[edge] = port[(np2 // 2 - np.arange(np2 + 1)) % len(port)]
    c[edge] = dog.collar(p[edge])
    p[edge & ((uv[:, 1] == 0) | (uv[:, 1] == 10)), 0] = 0.0
    soup = a.surface(p, f, c)
    soup[:, :, 3][soup[:, :, 0] == 0] = 0
    soup[:, :, 3:6] = a.unit(soup[:, :, 3:6])
    i, t = uv[f].mean(1).T
    mouth = (i < 15.75) & (t > 5.75)
    lip = mouth & (t < 7.25)
    for mask in [~mouth, lip, mouth & ~lip]:
        both = a.pair(soup[mask])
        if not np.any(mask & mouth):
            delta, ix = cKDTree(port).query(both[:, :, :3])
            both[delta < 1.0e-6, :3] = port[ix[delta < 1.0e-6]]
        yield both
