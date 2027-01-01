"""Tideglass brachial crown. Coordinates and spline stations in millimetres."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

from flockn.anatomy import bridge, grad, mirror, mix, rgb, ring, smooth, surface, unit

# R side, from the two dorsal seizers around to the short ventral arms.
# XYZ + radial gauge. The spacing tightens quite rapidly into the terminal coil.
PATHS = [
    [
        (16, 7, -91, 13.4),
        (18, 3, -112, 12.4),
        (22, -2, -133, 12.3),
        (28, -4, -151, 13.7),
        (34, -11, -169, 12.2),
        (36, -21, -183, 10),
        (36, -33, -190, 7.9),
        (35, -43, -189, 5.9),
        (34, -47, -181, 4.4),
        (34, -45, -174, 3.1),
        (34, -40, -171, 2.2),
        (34, -36.5, -173, 1.5),
        (34, -36.5, -176, 0.74),
    ],
    [
        (48, -7, -82, 12.8),
        (59, -6, -87, 11.9),
        (72, -4, -88, 12.4),
        (84, -6, -91, 11.4),
        (93, -12, -97, 9.4),
        (96, -21, -104, 7.2),
        (94, -29, -110, 5.5),
        (87, -34, -113, 4.2),
        (80, -34, -113, 3.2),
        (76, -31, -110, 2.3),
        (76, -28, -107, 1.5),
        (78.7, -26.6, -106, 0.78),
    ],
    [
        (41, -24, -88, 13.4),
        (47, -30, -103, 12.9),
        (56, -36, -113, 13.9),
        (66, -41, -120, 13.5),
        (74, -48, -125, 11.8),
        (77, -58, -130, 9.5),
        (75, -68, -134, 7.2),
        (68, -75, -136, 5.4),
        (59, -76, -135, 4),
        (53, -72, -133, 2.9),
        (52, -67, -131, 2.1),
        (54.5, -64, -130, 1.4),
        (57, -64.7, -130, 0.73),
    ],
    [
        (16, -40, -85, 13.8),
        (21, -49, -101, 13.4),
        (28, -60, -115, 13.4),
        (33, -74, -124, 12.3),
        (33, -86, -130, 9.7),
        (28, -96, -133, 7.4),
        (19, -100, -135, 5.4),
        (11, -98, -136, 4),
        (7, -92, -136, 3),
        (8, -87, -135, 2.2),
        (11, -85, -134, 1.45),
        (13.5, -87, -134, 0.74),
    ],
]
LURE = [
    (9, -15, -72, 7.6),
    (8, -19, -93, 7.4),
    (8, -23, -113, 6.0),
    (10, -32, -134, 4.6),
    (12, -48, -151, 2.8),
    (15, -65, -165, 1.72),
    (20, -78, -184, 1.26),
    (26, -92, -207, 1.23),
    (26, -103, -217, 1.50),
    (25, -109, -222, 2.55),
    (24, -115, -227, 4.8),
    (22, -123, -234, 7.0),
    (20, -130, -240, 7.4),
    (18, -135, -244, 5.8),
    (17, -137.5, -246, 3.35),
    (16.6, -138.4, -246.8, 1.85),
]


def path(i):
    if i == 4:
        return np.array(LURE, float)
    q = np.deg2rad(22.5 + 45 * i)
    return np.array([(40 * np.sin(q), -12 + 21 * np.cos(q), -74, 13.9), *PATHS[i]])


def name(i, side):
    return f"arm_{side}_{i}" if i != 4 else "lure_" + side


@lru_cache(None)
def spine(i):
    a = path(i)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1))]
    center = CubicSpline(d, a[:, :3], bc_type="natural")
    radius = PchipInterpolator(d, a[:, 3])
    # Transport the feeding surface along a rotation-minimizing frame, anchored
    # on the show side of each coil; no Frenet flips at the inflections.
    grid = np.linspace(0, d[-1], 501)
    T = unit(center(grid, 1))
    n = np.zeros_like(T)
    k = round((0.68 if i != 4 else 0.93) * 500)
    bias = unit(np.cross(T[k], center(grid[k], 2))) if i != 4 else [0.01, 0.84, -0.82]
    n[k] = unit(bias - np.dot(bias, T[k]) * T[k])
    for step in (-1, 1):
        for j in range(k + step, len(T) if step > 0 else -1, step):
            b = T[j] + T[j - step]
            n[j] = n[j - step] - b * (2 * np.dot(n[j - step], b) / np.dot(b, b))
    if i != 4:
        # Roll towards the hollow, but retain an exposed row of suckers.
        inner = unit(np.cross(n[k], T[k]))
        direction = np.sign(np.dot(inner, center(grid[k], 2)))
        angle = direction * ([0.84, 0.54, 0.48, 0.45][i] - 0.20 * smooth(0.65, 0.99, grid / d[-1]))
        n = np.cos(angle[:, None]) * n + np.sin(angle[:, None]) * np.cross(n, T)
    return d[-1], center, radius, CubicSpline(grid, n)


def frame(i, s):
    length, c, r, face = spine(i)
    t = unit(c(s, 1))
    v = unit(np.cross(t, face(s)))
    u = np.cross(v, t)
    return c(s), r(s), u, v, t


def shell(p, col, start, end):
    """Closed stack of rings with one pole at each end."""
    m, n = p.shape[:2]
    points = np.vstack((p.reshape(-1, 3), start, end))
    last = len(points) - 1
    f = [(last - 1, (j + 1) % n, j) for j in range(n)]
    for j in range(1, m):
        f.extend(bridge((j - 1) * n, j * n, n))
    f.extend((last, (m - 1) * n + j, (m - 1) * n + (j + 1) % n) for j in range(n))
    color = np.vstack((col.reshape(-1, 3), col[0].mean(0), col[-1].mean(0)))
    return surface(points, f, color), points


# Store the intrinsic station field, rather than inferring a bend from nearest
# bone: even adjacent wraps of a tight coil then deform independently.
_fields = {}


def field(key, game, points, stations):
    _fields[key, game] = cKDTree(points), stations


def arm(i, game):
    L, c, r, face = spine(i)
    m, n = (32, 10) if game else (61, 24)
    u = np.linspace(0, 1, m)
    s = L * (1.53 * u - 0.53 * u * u)
    p, w, U, V, T = frame(i, s)
    x, y = ring(n).T
    a = (2 * np.pi / n) * np.arange(n)[None, :]
    z = s[:, None] / L
    # Dorsal longitudinal muscle and scalloped transition to the sucker bed.
    ridge = (0.039 * np.cos(4 * a + 0.55 * np.sin(z * 8)) + 0.023 * np.cos(7 * a - 1.6 * z)) * (
        1 - 0.7 * z
    )
    point = p[:, None, :] + (w[:, None] * (1 + ridge))[..., None] * (
        0.95 * x[None, :, None] * U[:, None, :] + y[None, :, None] * V[:, None, :]
    )
    edge = x + 0.094 * np.sin(22 * z + 0.71 * i) + 0.035 * np.sin(42 * z + 3 * a)
    grain = 0.5 + 0.27 * np.cos(6 * a + 4 * z) + 0.23 * np.sin(20 * z - 3 * a)
    color = mix(rgb("131930"), rgb("39436b"), grain)
    copper = (
        0.47
        + 0.22 * np.sin(30 * z + 1.4 * i + 5 * a)
        + 0.25 * np.cos(51 * z - 3 * a + 1.7 * np.sin(5 * a + 9 * z))
        + 0.12 * np.sin(8 * a + 107 * z)
    ).clip(0, 1) ** 3
    color = mix(color, rgb("ce6729"), 0.94 * copper)
    color = mix(color, rgb("ac6345"), smooth(0.18, 0.46, edge) * 0.78)
    color = mix(color, mix(rgb("bc8064"), rgb("f5c6ad"), grain), smooth(0.41, 0.73, edge))
    color = mix(color, rgb("c68e76"), smooth(0.62, 0.99, z) * 0.48)
    # Rounded insertion behind the rig socket: never expose a flat root cap
    # at the border of the head's receiving web.
    root = p[0] - T[0] * 11.0
    shoulder = point[0] - p[0]
    point = np.concatenate(
        [[(root + T[0] * 2.1) + 0.55 * shoulder, (root + T[0] * 6) + 0.90 * shoulder], point]
    )
    color = np.concatenate([[color[0], color[0]], color])
    tri, pts = shell(point, color, root, p[-1] + T[-1] * w[-1] * 0.7)
    field(("arm", i), game, pts, np.r_[np.repeat(np.r_[0, 0, s], n), 0, L])
    return tri


def cup(center, u, v, axis, r, game, secondary):
    # Lathed foot, waist, flared nacre lip and countersunk amber throat.
    if game:
        n = 5 if secondary else 7
        profile = [(0.79, -0.62, "965c46"), (1, 0.44, "ffd9b8"), (0.60, 0.59, "fff5e1")]
    else:
        n = 8 if secondary else 10
        profile = [
            (0.82, -0.62, "975f47"),
            (0.83, 0.04, "cb9778"),
            (1, 0.32, "f7c39c"),
            (0.92, 0.57, "ffebd4"),
            (0.64, 0.65, "fff9ef"),
            (0.50, 0.49, "d49556"),
            (0.42, 0.23, "a96a30"),
        ]
    radial = ring(n) @ np.stack((u, v))
    points = np.stack([center + r * (a * radial + b * axis) for a, b, _ in profile])
    cols = np.stack([np.tile(rgb(color), (n, 1)) for _, _, color in profile])
    tri, pts = shell(
        points, cols, center - 0.68 * r * axis, center + (0.16 if game else 0.09) * r * axis
    )
    tri[-n:, 0, 6:] = rgb("78421f") if not game else rgb("95511c")
    return tri, pts


def cups(i, game):
    L, c, r, face = spine(i)
    tris = []
    pts = []
    stations = []
    for row in (0, 1):
        # Geometric spacing narrows with the arm. Bias the first row towards
        # the exposed edge and tuck the second inside the curl.
        sign = np.sign(np.dot(frame(i, 0.68 * L)[3], c(0.68 * L, 2)))
        angle = sign * (0.48 if row else -0.31)
        s = (0.39 if row else 0.33) * L
        while s < L * (0.81 if row else 0.944):
            p, w, U, V, T = frame(i, s)
            axis = np.cos(angle) * U + np.sin(angle) * V
            side = np.cross(axis, T)
            radius = (0.218 if row else 0.344) * w + 0.21
            center = p + axis * (0.954 * w + 0.04 * radius)
            tri, points = cup(center, T, side, axis, radius, game, row)
            tris.append(tri)
            pts.extend(points)
            stations.extend(s + (points - center) @ T)
            s += max(2.05, radius * (3.65 if row else 2.36)) * (1.17 if game else 1.0)
    field(("cups", i), game, np.array(pts), np.array(stations))
    return np.concatenate(tris)


def lure(game):
    L, c, r, face = spine(4)
    m, n = (35, 8) if game else (72, 16)
    z = np.linspace(0, 1, m)
    s = L * (1.63 * z - 0.63 * z * z)
    p, w, U, V, T = frame(4, s)
    x, y = ring(n).T
    blade = smooth(0.775, 0.918, s / L)[:, None]
    # Lens-shaped paddle with a raised midrib running down each face.
    h = 1 - blade * (0.72 - 0.11 * np.exp(-y * y * 28))
    point = p[:, None, :] + w[:, None, None] * (
        h[..., None] * x[None, :, None] * U[:, None, :] + y[None, :, None] * V[:, None, :]
    )
    base = grad(
        s / L,
        0,
        "282440",
        0.19,
        "462d36",
        0.43,
        "a97b68",
        0.72,
        "b89077",
        0.82,
        "c0aa94",
        1,
        "9edddd",
    )
    plate = grad(abs(y), 0, "997856", 0.16, "1c2e42", 0.56, "344764", 0.82, "5d83a9", 1, "d6ffff")
    cols = mix(base[:, None, :], plate[None, :, :], blade)
    tri, points = shell(point, cols, p[0] - T[0] * 2, p[-1] + T[-1] * 0.48)
    tris = [tri]
    pts = list(points)
    stations = list(np.r_[np.repeat(s, n), 0, L])
    rng = np.random.default_rng(71431)
    # Embedded warm beads on the pale spoon, visible without a texture.
    for j in range(13 if game else 29):
        d = L * (0.848 + 0.132 * ((j * 0.618) % 1))
        off = rng.uniform(0.13, 0.79) * (-1) ** j
        center, b, U, V, T = frame(4, d)
        h = 1 - smooth(0.775, 0.918, d / L) * (0.72 - 0.11 * np.exp(-off * off * 28))
        center = center + b * (off * V + np.sqrt(1 - off * off) * h * U)
        rad = rng.uniform(0.37, 0.83)
        k = 4 if game else 6
        circle = ring(k) @ np.stack([V, T])
        vertices = np.vstack(
            [center + rad * circle, center + 0.74 * rad * U, center - 1.72 * rad * U]
        )
        faces = []
        for a in range(k):
            faces.extend(((a, (a + 1) % k, k), ((a + 1) % k, a, k + 1)))
        tris.append(surface(vertices, faces, "ffcc70" if j % 4 else "fff5d8", vertices - center))
        pts.extend(vertices)
        stations.extend([d] * len(vertices))
    field(("lure", 4), game, np.array(pts), np.array(stations))
    return np.concatenate(tris)


def parts(game=False):
    for i in range(5):
        components = (
            [("lure", "pearl", lure(game))]
            if i == 4
            else [("arm", "skin", arm(i, game)), ("cups", "cup", cups(i, game))]
        )
        for kind, material, tri in components:
            for side in ("R", "L"):
                yield (
                    name(i, side).replace("arm", kind),
                    material,
                    tri if side == "R" else mirror(tri),
                )


def joints(i):
    return (
        np.array([0, 0.15, 0.30, 0.45, 0.58, 0.70, 0.81, 0.913])
        if i != 4
        else np.linspace(0, 0.9, 10)
    )


def bones():
    out = {}
    for side, sgn in [("R", 1), ("L", -1)]:
        for i in range(5):
            parent = "head"
            L, c, _, _ = spine(i)
            for j, p in enumerate(c(joints(i) * L)):
                b = f"{name(i, side)}_{j:02d}"
                out[b] = (parent, p * [sgn, 1, 1])
                parent = b
    return out


def weights(label, p):
    kind, side, *tail = label.split("_")
    i = int(tail[0]) if tail else 4
    q = p * ([1, 1, 1] if side == "R" else [-1, 1, 1])
    L = spine(i)[0]
    dist = np.full(len(q), np.inf)
    s = np.zeros(len(q))
    for game in [False, True]:
        if ((kind, i), game) not in _fields:
            continue
        tree, values = _fields[(kind, i), game]
        d, k = tree.query(q)
        s = np.where(d < dist, values[k], s)
        dist = np.minimum(d, dist)
    if np.any(dist > 1.0e-4):
        samples = np.linspace(0, L, 1001)
        idx = dist > 1.0e-4
        s[idx] = samples[cKDTree(spine(i)[1](samples)).query(q[idx])[1]]
    steps = joints(i)
    a = np.interp(s / L, steps, np.arange(len(steps)))
    k = np.floor(a).astype(int)
    f = a - k
    w = np.zeros((len(steps), len(p)))
    for j, v in [
        (-1, (1 - f) ** 3),
        (0, 4 - 6 * f * f + 3 * f**3),
        (1, 1 + 3 * f + 3 * f * f - 3 * f**3),
        (2, f**3),
    ]:
        w[np.clip(k + j, 0, len(steps) - 1), np.arange(len(p))] += v / 6
    return {f"{name(i, side)}_{j:02d}": row for j, row in enumerate(w)}


def pose(clip, u):
    t = 2 * np.pi * (u % 1)
    swim = clip == "Swim"
    signal = clip == "Signal"
    rot = {}
    for side, sgn in [("R", 1), ("L", -1)]:
        for i in range(5):
            for j, z in enumerate(joints(i)):
                phase = (2 if swim else 1) * t - 5 * z + 0.42 * i + 0.22 * sgn
                amp = (2.25 if swim else 1.28) * (0.66 + 0.78 * z)
                opening = (0.5 - 0.5 * np.cos(t)) ** 1.4 if signal else 0
                if i == 4:
                    angles = np.array(
                        [
                            amp * np.sin(phase),
                            amp * 0.44 * np.cos(phase),
                            amp * 0.43 * np.sin(phase - 0.7),
                        ]
                    )
                    angles += opening * np.array([0.9, -2.5, 1.4])
                else:
                    angles = np.array(
                        [
                            amp * np.sin(phase),
                            amp * 0.67 * np.cos(phase),
                            amp * 0.73 * np.sin(phase + 0.8),
                        ]
                    )
                    if j < 3:
                        angles += opening * np.array(
                            [[7.6, -1, 1], [4, -4, 1], [0.5, -4, 1], [-2, -3, -1]][i]
                        )
                    else:
                        _, c, _, _ = spine(i)
                        d = spine(i)[0] * z
                        angles -= opening * unit(np.cross(c(d, 1), c(d, 2))) * (6 + 9 * z)
                rot[f"{name(i, side)}_{j:02d}"] = angles * [1, sgn, sgn]
    return rot, {}
