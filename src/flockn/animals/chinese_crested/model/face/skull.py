"""Pip: the skin is lofted through sagittal ribs, then selectively remeshed."""

import dog
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import Delaunay, cKDTree

from flockn import anatomy as a

# From the stop and forehead (t=0) across cheek, mouth line (t=7), under
# the jaw to the throat (t=10). Ribs gradually roll around to meet neck.
# Triples: image-space u,v, anatomical half breadth in millimetres.
RIBS = [
    [
        (18, 96, 0),
        (17.4, 98, 0),
        (17.7, 101, 0),
        (19.1, 104, 0),
        (20.8, 107.4, 0),
        (22.3, 109.4, 0),
        (24.3, 110.6, 0),
        (26.3, 110.8, 0),
        (26.6, 111.9, 0),
        (29, 115.2, 0),
        (35, 118.3, 0),
    ],
    [
        (18.8, 95.1, 0),
        (18, 97.6, 2),
        (17.8, 101, 2),
        (18.8, 104.4, 2),
        (20.1, 107.9, 2),
        (21.6, 109.9, 2),
        (24, 111, 2),
        (26.3, 111, 2),
        (26.6, 112.3, 2),
        (29.4, 115.4, 2),
        (36, 118.6, 0),
    ],
    [
        (20.1, 94.4, 0),
        (19.3, 96.5, 4.5),
        (18.9, 101, 5),
        (19.4, 105.1, 5),
        (20.4, 108.3, 5),
        (21.9, 110.5, 5),
        (24.3, 111.6, 5),
        (26.8, 111.7, 4.9),
        (27.2, 112.8, 4.8),
        (30.3, 115.7, 4.6),
        (37.6, 118.9, 0),
    ],
    [
        (22, 93.5, 0),
        (21.4, 95, 6),
        (20.9, 99.2, 8.7),
        (21.1, 104.6, 9),
        (21.7, 108.3, 9.3),
        (23.1, 110.9, 9),
        (25.4, 112.3, 8.4),
        (27.7, 112.4, 7.8),
        (28, 113.6, 7.9),
        (31.6, 116.2, 7.3),
        (39.5, 119.1, 0),
    ],
    [
        (24.5, 92.2, 0),
        (24.2, 93.9, 6.4),
        (23.7, 98.4, 11.3),
        (23.6, 103.9, 12.8),
        (24.1, 108.4, 13),
        (25.6, 111.1, 12.9),
        (27.6, 112.9, 11.3),
        (29.6, 113, 10.4),
        (29.7, 114.2, 10.7),
        (33.4, 116.6, 9.1),
        (41.4, 119.1, 0),
    ],
    [
        (28, 90.5, 0),
        (27.7, 92.3, 6.7),
        (27.2, 97.3, 12.5),
        (27.1, 103, 15.3),
        (27.7, 108.5, 15.9),
        (28.9, 111.6, 15.3),
        (30.4, 113.3, 13.6),
        (31.8, 113.5, 12.2),
        (32, 114.8, 12.8),
        (35.8, 117, 10.7),
        (43.8, 119, 0),
    ],
    [
        (33, 88.2, 0),
        (32.6, 90.3, 7),
        (32.3, 95.9, 13),
        (32.2, 102, 16.1),
        (32.7, 107.4, 17.2),
        (33.6, 111.8, 16.8),
        (34.6, 113.6, 14.9),
        (35.3, 113.9, 13.5),
        (35.5, 115.1, 14.2),
        (39, 117.2, 11.4),
        (46.5, 118.8, 0),
    ],
    [
        (38.5, 86, 0),
        (38.5, 88.2, 7.1),
        (38.4, 93.7, 12.7),
        (38.4, 100.4, 15.9),
        (38.4, 106.9, 17),
        (38.8, 111.4, 17.1),
        (39, 113.4, 15.8),
        (39.2, 114, 14.3),
        (39.4, 115.3, 15.2),
        (43.2, 117.1, 12.4),
        (50, 118.65, 0),
    ],
    [
        (44, 83.9, 0),
        (44, 86.1, 7.3),
        (44, 92.2, 12.9),
        (44, 99.6, 15.6),
        (44, 105.4, 17.2),
        (44, 110.9, 17.5),
        (44, 112.9, 16.5),
        (44, 113.6, 15.3),
        (44, 114.9, 16.3),
        (47, 116.9, 13.3),
        (54, 118.55, 0),
    ],
    [
        (49, 82, 0),
        (49, 84.3, 7.3),
        (49, 90, 13.1),
        (49, 97.1, 15.9),
        (49, 104, 17.3),
        (49, 109.8, 18.1),
        (49, 111.9, 17.5),
        (49, 112.7, 16.3),
        (49, 114.2, 17.2),
        (51.7, 116.6, 14.2),
        (58, 118.6, 0),
    ],
    [
        (54, 79.6, 0),
        (54, 81.7, 7.8),
        (54, 87.6, 13.9),
        (54, 95.2, 16.3),
        (54, 103, 17.7),
        (54, 108.8, 18.8),
        (54, 111.1, 18.4),
        (54, 111.8, 17.2),
        (54, 113.7, 18),
        (56.3, 116.3, 15.3),
        (61.6, 118.7, 0),
    ],
    [
        (58.5, 76, 0),
        (58.6, 78.3, 8.4),
        (58.4, 84.7, 15.1),
        (58.3, 92.8, 17.5),
        (58.3, 101.6, 18.5),
        (58.3, 108.4, 19.6),
        (58.3, 110.7, 19),
        (58.3, 111.5, 18.1),
        (58.3, 113.2, 18.9),
        (60, 116.1, 16.2),
        (65.3, 118.7, 0),
    ],
    [
        (62, 72.2, 0),
        (62, 74.3, 9),
        (62, 80.4, 16.7),
        (62, 89.5, 19.3),
        (62, 99.3, 20.5),
        (62, 106.7, 20.9),
        (62, 110.2, 20.1),
        (62, 111.5, 19.6),
        (62, 113.5, 19.7),
        (64, 116, 16.7),
        (68.6, 118.5, 0),
    ],
    [
        (66, 68.5, 0),
        (66, 70.1, 10.4),
        (66, 76.1, 19.5),
        (66, 85.5, 22.4),
        (66, 96.7, 23.1),
        (66, 104.8, 22.7),
        (66, 109.6, 21.5),
        (66, 112.5, 20.9),
        (66, 114.5, 19.9),
        (67.8, 116.4, 16.6),
        (71.4, 118.25, 0),
    ],
    [
        (70.5, 65.4, 0),
        (70.5, 66.9, 11.4),
        (70.5, 72.9, 22.8),
        (70.5, 82.2, 26.9),
        (70.5, 93.8, 26.7),
        (70.5, 102, 25.5),
        (70.5, 108.4, 23.5),
        (70.5, 112.1, 22),
        (70.5, 114.8, 20.3),
        (71.6, 116.65, 16.2),
        (74.2, 118.15, 0),
    ],
    [
        (76, 62.4, 0),
        (76, 64.1, 12.6),
        (76, 70.5, 24.5),
        (76, 80, 30.6),
        (76, 92, 30),
        (76, 101, 28),
        (76, 107, 25),
        (76, 111.7, 23.2),
        (76, 115, 20.7),
        (76, 117, 15.3),
        (77.3, 118.2, 0),
    ],
    [
        (83, 59.6, 0),
        (83, 61.9, 13.5),
        (83, 68, 25.5),
        (83, 78.6, 32.1),
        (83, 90.1, 32.6),
        (83, 99.1, 30.6),
        (83, 106.7, 27.7),
        (83, 112, 23.5),
        (82.6, 115.6, 18.5),
        (81.5, 117.8, 12.5),
        (80.5, 118.55, 0),
    ],
    [
        (92, 57.6, 0),
        (92, 60, 14.1),
        (92, 66.1, 26),
        (92, 76.5, 33.2),
        (92, 88.7, 34.5),
        (92, 98.4, 32.4),
        (91.8, 106, 29.1),
        (90, 112, 23.7),
        (88.5, 116.2, 17.4),
        (86, 118.6, 10.5),
        (83.8, 119.3, 0),
    ],
    [
        (102, 57, 0),
        (102, 59.3, 14.3),
        (102, 65.7, 26.1),
        (102, 76.2, 34.5),
        (102, 87.7, 35.7),
        (102, 98, 33),
        (101, 105.9, 28.3),
        (99, 112.1, 22.9),
        (95, 116.7, 16.3),
        (90, 119.45, 9.3),
        (86.7, 120.5, 0),
    ],
    [
        (113, 59, 0),
        (113, 61.2, 14.2),
        (113, 67.4, 25.9),
        (113, 77, 33.7),
        (113, 88.2, 34.1),
        (112, 98.1, 30.7),
        (110, 106.6, 26),
        (106, 113.3, 21.8),
        (100.6, 118.1, 16.5),
        (94, 121.1, 9.4),
        (89, 122.1, 0),
    ],
    [
        (123, 66.5, 0),
        (123, 68.8, 13),
        (123, 75.7, 23.3),
        (123, 83.2, 28.4),
        (122, 91.5, 29.2),
        (120, 100.2, 28.1),
        (116.5, 108.4, 25.1),
        (111, 115, 21.2),
        (104, 119.8, 16),
        (96.3, 122.8, 8.7),
        (91, 124.1, 0),
    ],
    [
        (132, 80, 0),
        (132, 82, 11.1),
        (131, 87, 20.2),
        (129.5, 93, 25.2),
        (127, 99.6, 27),
        (124.5, 106, 26.9),
        (120.2, 112.3, 24.8),
        (114.3, 117.3, 21.3),
        (107.2, 121.9, 15.7),
        (99.5, 125, 8.1),
        (92.6, 126.4, 0),
    ],
    [
        (139, 94, 0),
        (138.5, 95.5, 10.6),
        (137, 99.1, 18.3),
        (134.3, 103.2, 23.5),
        (131, 108, 26.2),
        (127, 112.5, 27),
        (121.9, 117.1, 25.6),
        (115.2, 121.7, 21.8),
        (107.7, 125.1, 16),
        (100, 127.4, 8.3),
        (93.4, 128.3, 0),
    ],
    [
        (144, 108, 0),
        (143, 109, 10.1),
        (140.7, 111.6, 18),
        (136.4, 114.7, 23.4),
        (131, 117.8, 26.5),
        (125, 120.6, 27.8),
        (118.4, 123.4, 26.6),
        (111.7, 126.3, 22.5),
        (104.4, 128.6, 16.5),
        (97.9, 129.8, 8.6),
        (93.7, 130, 0),
    ],
    [
        (147, 121, 0),
        (145.8, 121.7, 9.3),
        (142.5, 123, 17.4),
        (137.1, 124.6, 23.4),
        (130.1, 126.1, 27.4),
        (121.8, 127.3, 29),
        (113.9, 128.4, 27.5),
        (106.6, 129.6, 23.2),
        (100.2, 130.6, 16.9),
        (95.7, 131.1, 8.95),
        (93.9, 131.2, 0),
    ],
    [(121.5 + 30.5 / dog.S * np.cos(t), 132, 30 * np.sin(t)) for t in np.linspace(0, np.pi, 11)],
]


def make_splines():
    # Mirror the controls across sagittal seams before fitting.
    rib = np.asarray(RIBS)
    # Round the underside of the neck into the shared horizontal cut.
    rib[18:25, 6:10, 0] = [
        [101, 98, 94.5, 89.8],
        [108, 101, 96, 92],
        [111, 102, 96.9, 93.35],
        [112.5, 102.6, 97.4, 94],
        [112.6, 103, 97.8, 94.4],
        [112.3, 103.65, 98.35, 94.75],
        [112.4, 104.5, 98.9, 95.12],
    ]
    rib[19:25, 6:9, 2] = [
        [26.9, 22.6, 16.7],
        [26.6, 22.5, 16.6],
        [26.5, 22.6, 16.6],
        [26.7, 22.9, 16.7],
        [27.3, 23.35, 17.0],
        [27.95, 23.9, 17.4],
    ]
    mirror = [1, 1, -1]
    rib = np.concatenate([rib[:, 2:0:-1] * mirror, rib, rib[:, -2:-4:-1] * mirror], 1)
    rib = np.concatenate([rib[2:0:-1] * mirror, rib])
    return [
        RectBivariateSpline(np.arange(-2, 26), np.arange(-2, 13), r) for r in rib.transpose(2, 0, 1)
    ]


SURF = make_splines()

# Follicle beds without whisker geometry; last two are the characteristically
# larger, isolated papillae of cheek and jowl. Centre (rib,t), half width mm.
PAPILLAE = [
    (4.3, 3.21, 0.80),
    (5.23, 3.05, 0.71),
    (6.17, 3.04, 0.68),
    (7.1, 3.0, 0.60),
    (4.02, 3.78, 0.68),
    (4.94, 3.74, 0.83),
    (5.82, 3.66, 0.78),
    (6.59, 3.53, 0.83),
    (7.45, 3.57, 0.74),
    (8.3, 3.56, 0.69),
    (4.6, 4.32, 0.6),
    (5.45, 4.31, 0.76),
    (6.21, 4.27, 0.73),
    (6.97, 4.21, 0.83),
    (7.78, 4.08, 0.86),
    (8.72, 4.02, 0.70),
    (15.3, 5.83, 1.95),
    (16.67, 3.87, 1.85),
]


def detail_samples(uv, game):
    # Convert mm to local UV increments for each patch, keeping a Delaunay
    # guard ring in the silhouette on the same shell as the rest of the head.
    groups = []
    for i, t, r in PAPILLAE:
        center = np.array([i, t])
        di, dt = [np.linalg.norm([s.ev(i, t, dx=j, dy=1 - j) for s in SURF]) for j in (1, 0)]
        rate = np.array([di, dt]) / r
        d = np.linalg.norm((uv - center) * rate, axis=1)
        uv = uv[d > (1.2 if game else 1.05)]
        layers = ([0.55] if r < 1 else [0.36, 0.84]) if game else [0.22, 0.46, 0.72, 0.98]
        ring = a.ring((6 if game else 10) + (2 if r > 1 else 0)) / rate
        groups.extend([center[None, :]] + [center + radius * ring for radius in layers])
    return np.vstack([uv, *groups])


def sculpt(uv, p, c):
    i, t = uv.T
    # Geometric pores, each ring slightly raised with a darker dimple in it.
    for u, v, r in PAPILLAE:
        m = (np.abs(i - u) < 0.65) & (np.abs(t - v) < 0.5)
        q = sample(np.array([[u, v]]))[0][0]
        distance = np.linalg.norm(p[m] - q, axis=1)
        d = distance / r
        if r > 1:
            lift = 0.70 * np.exp(-((d / 0.71) ** 2)) - 0.24 * np.exp(-((d / 0.21) ** 2))
            tint = 0.67 * np.exp(-((d / 0.87) ** 2))
        else:
            lift = 0.18 * np.exp(-((d / 0.73) ** 2)) - 0.265 * np.exp(-((d / 0.3) ** 2))
            tint = 0.23 * np.exp(-((d / 0.87) ** 2))
        p[m, 0] += lift
        c[m] = a.mix(
            a.mix(c[m], a.rgb("c58f7b"), tint), a.rgb("4c332e"), 0.89 * np.exp(-((d / 0.38) ** 2))
        )


def sample(uv):
    i, t = uv.T
    u, v, x = [s.ev(i, t) for s in SURF]
    x[(i == 0) | (t == 0) | (t == 10)] = 0.0
    # Set the nasal foundation back under the dark nostril wells.
    setback = np.exp(-(((x - 5.8) / 4.8) ** 4) - ((v - 100.2) / 4.0) ** 4) * a.smooth(24.0, 18.0, u)
    # Cushion over the canine, gently roll the lip into the seam and
    # continue the philtrum from the nose. Folds are sculpted into the skin.
    taper = a.smooth(14.0, 10.0, i)
    pad = np.exp(-(((i - 5.6) / 3.3) ** 2) - ((t - 4.5) / 1.7) ** 2)
    phil = (
        np.exp(-((x / 0.61) ** 2))
        * a.smooth(2.0, 0.0, i)
        * a.smooth(2, 3, t)
        * a.smooth(9.3, 7.0, t)
    )
    turn = np.exp(-(((t - 7.0) / 0.42) ** 2)) * a.smooth(12.6, 11.0, i)
    v -= 0.57 * np.exp(-(((i - 7.6) / 4.0) ** 2) - ((t - 6.8) / 1.5) ** 2)
    x += 0.56 * pad - 0.39 * turn * a.smooth(1, 5, i)
    x += 0.067 * np.cos((t - 3.63) * 10 + i * 0.9) * pad
    # Shape the narrow temporal hollow, zygoma, jaw and the small curl
    # at the corner of the mouth without affecting the ear attachment.
    x += -0.99 * np.exp(-(((u - 88.0) / 11.0) ** 2) - ((v - 72.0) / 6.0) ** 2)
    x += 0.78 * np.exp(-(((u - 89.0) / 11.0) ** 2) - ((v - 93.0) / 7.0) ** 2)
    x -= 0.58 * np.exp(-(((u - 65.0) / 6.0) ** 2) - ((v - 105.0) / 4.0) ** 2)
    x += 0.52 * np.exp(-(((i - 12.45) / 0.66) ** 2) - ((t - 6.4) / 0.79) ** 2)
    x -= 0.20 * np.exp(-(((i - 12.63) / 0.55) ** 2) - ((t - 7.05) / 0.41) ** 2)
    x *= 1.0 - 0.051 * np.exp(-(((t - 8.4) / 0.85) ** 2)) * taper
    x[(i == 0) | (t == 0) | (t == 10)] = 0.0
    u += 3.55 * setback + 0.52 * phil + 0.56 * turn * a.smooth(6, 1, i)
    u -= 0.75 * np.exp(-(((i - 1.0) / 2.7) ** 2) - ((t - 4.5) / 1.26) ** 2)
    p = dog.at(u, v, x)
    p[:, 1] += 1.20 * np.exp(-(((u - 61) / 11) ** 2) - ((v - 111) / 5.8) ** 2)
    lip = a.smooth(12.9, 11.1, i)
    depth = np.exp(-(((t - 7) / 0.67) ** 2)) * lip
    c = a.grad(v, 57, "877573", 80, "856e69", 102, "8f7168", 116, "83655c", 132, "886d66")
    c = a.mix(c, a.rgb("aa7e6d"), 0.37 * np.exp(-(((u - 35) / 23) ** 2) - ((v - 103) / 10) ** 2))
    c = a.mix(
        c, a.rgb("543c3b"), 0.55 * np.exp(-(((u - 20.0) / 6.0) ** 2) - ((v - 101.0) / 9.0) ** 2)
    )
    c = a.mix(
        c, a.rgb("59413b"), 0.25 * np.exp(-(((u - 65.0) / 8.0) ** 2) - ((v - 107.0) / 5.0) ** 2)
    )
    c = a.mix(c, a.rgb("70524b"), a.smooth(5, 7, t) * lip * 0.85)
    c = a.mix(c, a.rgb("2d1b1a"), depth)
    c = a.mix(c, a.rgb("443031"), phil)
    return p, c


SOCKET = np.array([13.66, 2.33])
REACH = np.array([3.3, 1.67])


def rim(n):
    # Reparameterize the elliptical cut by polar angle in the orbital frame.
    # This makes upper and lower lid samples align exactly when closed.
    from .eyes import C, H, U

    phi = np.linspace(-np.pi, 3 * np.pi, 721)

    def point(th):
        return SOCKET + REACH * np.column_stack([np.cos(th), -np.sin(th)])

    p, _ = sample(point(phi))
    polar = np.unwrap(np.arctan2((p - C) @ H, (p - C) @ U))
    return point(np.interp(np.arange(n) * (2 * np.pi / n), polar, phi))


def skin(game, n):
    nport = 12 if game else 24
    # Adapt density across perioral folds and avoid cutting extra neck edges.
    pts = []
    for i in np.linspace(0, 25, 51 if game else 126):
        if i == 25:
            t = np.linspace(0, 10, nport + 1)
        elif i < 13:
            t = np.linspace(0, 10, 21 if game else 51)
            t = np.unique(np.r_[t, np.arange(6, 8, 0.25 if game else 0.1).round(4), 10.0].round(4))
        else:
            t = np.linspace(0, 10, 21 if game else 51)
        # Chamfer two singular UV corners along the philtrum seam.
        if i == 0:
            t = t[1:-1]
        pts.extend((i, j) for j in t)
    uv = detail_samples(np.array(pts), game)
    uv = np.vstack(
        [rim(n), uv[np.linalg.norm((uv - SOCKET) / REACH, axis=1) > 1 + (0.09 if game else 0.04)]]
    )
    f = Delaunay(uv).simplices
    f = f[f.max(axis=1) >= n]
    p, c = sample(uv)
    port = dog.port(game)[(nport // 2 - np.arange(nport + 1)) % (nport * 2)].copy()
    port[[0, -1], 0] = 0.0
    sculpt(uv[n:], p[n:], c[n:])
    p[uv[:, 0] == 25] = port
    c[uv[:, 0] == 25] = dog.SKIN
    skin = a.surface(p, f, c)
    middle = skin[:, :, 0] == 0
    skin[:, :, 3][middle] = 0
    skin[:, :, 3:6] = a.unit(skin[:, :, 3:6])
    both = a.pair(skin)
    # Use the actual port points on both halves, including round-off at
    # pi/2 and 3pi/2, so direct indexing on exact coordinates is safe.
    ring = dog.port(game)
    hit = both[:, :, 1] == ring[0, 1]
    both[hit, :3] = ring[cKDTree(ring).query(both[hit, :3])[1]]
    return both
