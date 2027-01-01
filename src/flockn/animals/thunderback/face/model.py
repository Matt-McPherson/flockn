"""Cairn face: hand-laid cross-sections, carved dermis, and lofted locks (cm)."""

from functools import lru_cache

import numpy as np
from rig import HEAD, JAW, SEED
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator

from flockn.anatomy import bridge, grad, mirror, rgb, ring, smooth, surface, unit

SOCKETS = {
    "neck_bind": HEAD.tolist(),
    "jaw_hinge": JAW.tolist(),
    "eye_R": [67, 1120, -612],
    "eye_L": [-67, 1120, -612],
    "nose_tip": [0, 1078, -708],
    "lip_seal": [0, 968, -696],
}


def G(x):
    return np.exp(-np.square(x))


@lru_cache(None)
def triangles(n, m):
    f = sum((bridge(i * n, (i + 1) * n, n) for i in range(m - 1)), [])
    f.extend((m * n, (j + 1) % n, j) for j in range(n))
    f.extend((m * n + 1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n) for j in range(n))
    return np.asarray(f)


def solid(v, c, poles=None):
    """Close both ends of a sculptural ring surface, orient, and smooth it."""
    m, n = v.shape[:2]
    c = np.broadcast_to(c, v.shape)
    xyz = np.vstack((v.reshape(-1, 3), [v[0].mean(0), v[-1].mean(0)] if poles is None else poles))
    tint = np.vstack((c.reshape(-1, 3), c[0].mean(0), c[-1].mean(0)))
    f = triangles(n, m)
    d = xyz[f] - xyz.mean(0)
    if np.einsum("ij,ij->i", np.cross(d[:, 1], d[:, 2]), d[:, 0]).sum() < 0:
        f = f[:, ::-1]
    a, b, d = xyz[f].transpose(1, 0, 2)
    cross = np.cross(b - a, d - a)
    N = np.zeros_like(xyz)
    for j in range(3):
        np.add.at(N, f[:, j], cross)
    T = surface(xyz, f, np.clip(tint, 0, 1), unit(N))
    # Concave corners on tight engraved folds keep their geometric orientation.
    bad = np.einsum("ijk,ik->ij", T[:, :, 3:6], unit(cross)) <= 0.003
    T[:, :, 3:6] = np.where(bad[:, :, None], unit(cross)[:, None, :], T[:, :, 3:6])
    return T


def profile(rows, m, t=None):
    keys = np.linspace(0, 1, len(rows))
    t = np.linspace(0, 1, m) if t is None else t
    return PchipInterpolator(keys, np.asarray(rows), axis=0)(t).T


def skull(game):
    # y, breadth, anterior and posterior skull outlines, transverse crest drift.
    rows = [
        (951, 8, -450, -308, 0),
        (972, 104, -510, -246, 0),
        (1015, 164, -555, -193, 0),
        (1070, 176, -584, -180, 0),
        (1122, 175, -603, -184, 0),
        (1170, 160, -620, -200, 0),
        (1216, 147, -630, -232, 0),
        (1261, 128, -614, -274, 0),
        (1304, 105, -583, -325, 1),
        (1343, 83, -550, -366, 3),
        (1370, 52, -517, -407, 4),
        (1385, 24, -492, -442, 4),
        (1390, 2, -470, -466, 4),
    ]
    y, r, front, back, drift = profile(rows, 29 if game else 63)[:, :, None]
    s, c = ring(40 if game else 90).T
    phi = np.arctan2(s, c)
    x = drift + r * s
    z = (front + back) / 2 - (back - front) / 2 * c
    # Striations converge at the sagittal ridge and rake back over the nape.
    phase = phi + (y - 1230) * 0.004 + 0.16 * np.sin((y - 1100) * 0.016 + 2 * phi)
    fine = (
        0.50 * np.sin(34 * phase)
        + 0.23 * np.sin(63 * phase + 0.71 * np.sin(y * 0.029))
        + 0.27 * np.sin(17 * phase)
    )
    taper = smooth(2, 33, r)
    x = x + 2.7 * fine * s * taper
    z = z - 2.7 * fine * c * taper
    y = np.broadcast_to(y, z.shape)
    tone = 0.46 + 0.23 * fine + 0.16 * c + 0.10 * np.sin(y * 0.014 + phi * 3)
    base = grad(tone, 0, "191b23", 0.50, "272934", 1, "484956")
    # One continuous cream crescent, tapering before ears, not separate pellets.
    line = 1210 - 0.00355 * x * x + 1.4 * np.sin(x * 0.097) + 0.9 * np.sin(x * 0.32)
    w = (1 - smooth(7, 19, abs(y - line))) * (1 - smooth(113, 143, abs(x))) * smooth(0.42, 0.69, c)
    ivory = grad(
        0.57 + 0.24 * fine + 0.16 * np.sin(phi * 8), 0, "8f877f", 0.5, "beb5a1", 1, "f2e6d5"
    )
    return solid(np.stack((x, y, z), -1), base + (ivory - base) * w[..., None])


def dermis(x, y, z, front):
    """Displacements in z. Gaussian incisions live in the actual skin mesh."""
    X = abs(x)
    # Broad supraorbital torus, glabella and the plane of the cheek bone.
    arch = 1146 + 11 * G((X - 66) / 39) - 0.0013 * (X - 65) ** 2
    ridge = G((y - arch) / 15) * G((X - 64) / 68)
    eyeY = 1120 - 0.044 * (X - 67)
    orbit = G((X - 67) / 29) * G((y - eyeY) / 14)
    cheek = G((X - 110) / 29) * G((y - 1094 + 0.33 * (X - 100)) / 21)
    bridge = G(x / 33) * G((y - 1113) / 33)
    alar = G((X - 37) / 30) * G((y - 1064) / 21)
    tip = G(x / 36) * G((y - 1078) / 16)
    nose_seam = G(x / 5.1) * G((y - 1050) / 15)
    # Each nostril is a recessed flared basin, oblique in the alar plane.
    u = (X - 34) / 17.4
    w = (y - 1062 - 0.26 * (X - 34)) / 10.5
    rr = u * u + w * w
    nostril = np.exp(-1.21 * rr**1.50)
    rim = G((np.sqrt(rr) - 1.02) / 0.39)
    philtrum = G(x / 7.7) * G((y - 1026) / 17)
    alar_fold = 3.7 * G((X - (51 + 0.020 * (y - 1073) ** 2)) / 2.45) * G((y - 1061) / 22)
    wrinkle = np.zeros_like(x)
    # Wrinkles arc around the lower eyelids and flow towards the nose and temple.
    for k in range(4):
        track = (
            1106 - k * 6.9 - 0.0107 * (X - (69 + k * 1.7)) ** 2 + 0.85 * np.sin(X * 0.10 + k * 1.5)
        )
        fade = G((X - (65 + k * 10)) / 38) * (1 - smooth(134, 150, X))
        wrinkle += (2.45 - 0.28 * k) * fade * G((y - track) / (1.52 + k * 0.21))
        wrinkle -= (1.25 - 0.13 * k) * fade * G((y - track - 2.65) / 1.8)
    for k in range(3):
        track = 1164 + k * 7.2 - 0.0062 * (X - 66) ** 2 + 1.42 * np.sin(X * 0.111 + k * 1.7)
        fade = G((X - 64) / 56)
        wrinkle += (2.4 - 0.49 * k) * fade * G((y - track) / 1.59)
    for k in range(3):
        track = 7.7 + k * 9 + 0.013 * (y - 1141) ** 2 + 0.92 * np.sin(y * 0.32 + k)
        wrinkle += (2.26 - k * 0.43) * G((X - track) / 1.6) * G((y - 1144) / 22)
    # Grain, not dither: small irregular physical corrugations in the lip and cheeks.
    pores = (
        0.23 * np.sin(1.23 * x + 0.46 * y + 0.21 * np.sin(y * 0.59)) * np.sin(1.12 * y - 0.27 * x)
    )
    pores += 0.19 * np.sin(0.53 * x - 0.83 * y) * np.sin(0.37 * x + 0.49 * y)
    labial = (
        (G((X - 71) / 41) * G((y - 999) / 23))
        * 0.95
        * np.sin(0.70 * x + 0.096 * y + 0.42 * np.sin(y * 0.12))
    )
    for k in range(3):
        yarc = 1012 + k * 10 - 0.0023 * x * x + 1.3 * np.sin(x * 0.104 + k)
        wrinkle += 1.96 * G((y - yarc) / 1.85) * G((X - 54) / 30)
    return (
        z
        + front
        * (
            -37 * ridge
            + 21 * orbit
            - 19 * cheek
            - 14 * bridge
            - 32 * alar
            - 26 * tip
            + 36 * nostril
            - 7.8 * rim
            + alar_fold
            + 4.1 * nose_seam
            + 3.3 * philtrum
            + wrinkle
            + pores
            + labial
        ),
        front * nostril,
        front * orbit,
        front * ridge,
        front * wrinkle,
    )


def maxilla(game):
    # Closed back/cap -> recessed palate -> labial edge -> cheeks -> forehead.
    # y front, y rear, width, z front, z back, y loss nearer the corner, rounding.
    rows = [
        (1003, 1002, 7, -519, -508, 0, 1.0),
        (1000, 997, 48, -595, -438, 3, 0.65),
        (983, 994, 84, -650, -425, 7, 0.64),
        (972, 990, 103, -681, -421, 11, 0.62),
        (968, 991, 113, -696, -420, 15, 0.58),
        (973, 992, 116, -702, -419, 15, 0.60),
        (984, 995, 118, -699, -418, 14, 0.60),
        (998, 1005, 121, -686, -420, 13, 0.61),
        (1019, 1017, 126, -674, -433, 10, 0.66),
        (1043, 1041, 135, -668, -443, 7, 0.71),
        (1063, 1063, 145, -666, -452, 5, 0.73),
        (1089, 1088, 150, -636, -458, 2, 0.75),
        (1117, 1113, 148, -614, -462, 0, 0.81),
        (1146, 1138, 147, -622, -462, 0, 0.78),
        (1170, 1165, 142, -627, -462, 0, 0.76),
        (1196, 1193, 133, -605, -461, 0, 0.77),
        (1216, 1218, 108, -581, -465, 0, 0.88),
        (1230, 1230, 67, -567, -470, 0, 0.90),
        (1236, 1236, 4, -511, -500, 0, 1),
    ]
    m, n = (38, 56) if game else (94, 104)
    yf, yb, r, zf, zb, fall, power = profile(rows, m)[:, :, None]
    s, c = ring(n).T
    x = r * s
    q = np.maximum(0, c) ** power
    rear = np.maximum(0, -c)
    middle = zf * 0.31 + zb * 0.69
    z = middle + (zf - middle) * q + (zb - middle) * rear
    y = yf + (yb - yf) * np.minimum(1, 1 - c) ** 2.14 - fall * s * s * np.maximum(c, 0) ** 0.34
    t = np.linspace(0, 1, m)[:, None]
    vis = smooth(0.20, 0.30, t) * smooth(0.12, 0.65, c)
    z, nostril, orbit, ridge, crease = dermis(x, y, z, vis)
    z -= 7.5 * G((y - 991 + 0.0016 * x * x) / 9) * G(x / 94) * vis
    z += 4.0 * G((y - 1008) / 12) * G(x / 60) * vis
    tint = (
        0.55
        + 0.075 * np.sin(0.028 * x + 0.023 * y)
        + 0.024 * np.sin(0.53 * x + 0.25 * y)
        - 0.26 * orbit
        + 0.12 * ridge
        - 0.083 * crease
        + 0.019 * np.sin(0.26 * x - 0.32 * y)
    )
    col = grad(tint, 0, "201a1c", 0.35, "362f30", 0.58, "4d423e", 0.83, "605653", 1, "746660")
    lip = (
        (1 - smooth(0.08, 0.20, abs(t - 0.245)))
        * smooth(0.35, 0.90, c)
        * G((y - (968 - 8 * (x / 100) ** 2)) / 12)
    )
    col = col + (rgb("302426") - col) * lip[..., None] * 0.79
    col *= (1 - 0.92 * nostril**0.73)[..., None]
    inner = 1 - smooth(0.17, 0.25, t)
    col = col + (rgb("332226") - col) * inner[..., None]
    return solid(np.stack((x, y, z), -1), col)


def mandible(game):
    # Capsule lower pole, bony chin, lower lip, and turned-in mouth floor.
    rows = [
        (855, 932, 4, -600, -593, 0, 1),
        (863, 941, 43, -647, -484, 4, 0.76),
        (887, 952, 76, -665, -454, 10, 0.70),
        (911, 968, 96, -678, -441, 13, 0.65),
        (936, 979, 106, -688, -424, 13, 0.59),
        (951, 987, 110, -697, -422, 11, 0.59),
        (962, 990, 110, -699, -422, 13, 0.58),
        (968, 992, 110, -693, -423, 13, 0.59),
        (962, 990, 106, -679, -425, 12, 0.62),
        (952, 984, 97, -662, -430, 10, 0.66),
        (941, 976, 81, -638, -443, 6, 0.76),
        (934, 966, 59, -601, -458, 2, 0.81),
        (938, 942, 4, -522, -511, 0, 1),
    ]
    m, n = (22, 40) if game else (39, 72)
    yf, yb, r, zf, zb, fall, power = profile(rows, m)[:, :, None]
    s, c = ring(n).T
    x = r * s
    q = np.maximum(0, c) ** power
    rear = np.maximum(0, -c)
    middle = zf * 0.31 + zb * 0.69
    z = middle + (zf - middle) * q + (zb - middle) * rear
    y = yf + (yb - yf) * np.minimum(1, 1 - c) ** 2.14 - fall * s * s * np.maximum(c, 0) ** 0.34
    t = np.linspace(0, 1, m)[:, None]
    groove = 0.86 * np.sin(0.57 * x - 0.033 * y + 0.58 * np.sin(0.11 * y)) + 0.32 * np.sin(
        1.10 * x + 0.55 * y
    ) * np.sin(0.90 * y)
    z += groove * smooth(0.14, 0.77, c) * (1 - smooth(0.48, 0.69, t))
    tint = (
        0.44
        + 0.10 * np.cos(0.019 * x + 0.043 * y)
        + 0.07 * np.sin(0.31 * x + 0.54 * y)
        + 0.08 * groove
    )
    col = grad(tint, 0, "211a1d", 0.43, "413632", 0.78, "5c5049", 1, "6c5c53")
    lip = G((t - 0.51) / 0.12) * smooth(0.12, 0.55, c)
    col += (rgb("382a2b") - col) * lip[..., None] * 0.55
    inner = smooth(0.59, 0.76, t)
    col += (rgb("342327") - col) * inner[..., None]
    return solid(np.stack((x, y, z), -1), col)


def ribbon(points, radii, span, m, n, color, phase=0.0, grooves=0.0, twist=0.0):
    """Parallel-section sculptural sweep; long-wave flow and raised axial flutes."""
    t = np.linspace(0, 1, m)
    p = profile(points, m, t).T
    r, d = profile(radii, m, t)[:, :, None]
    W = unit(
        np.asarray(span)
        - np.sum(unit(np.gradient(p, axis=0)) * span, axis=1)[:, None]
        * unit(np.gradient(p, axis=0))
    )
    N = unit(np.cross(W, np.gradient(p, axis=0)))
    s, c = ring(n).T
    a = np.arctan2(s, c)
    flutes = np.cos(7 * a + phase + twist * t[:, None] + 0.44 * np.sin(8 * t[:, None] + a * 2))
    fine = (
        0.66 * flutes
        + 0.21 * np.sin(14 * a + 3 * phase + twist * t[:, None] * 1.9)
        + 0.13 * np.sin(3 * a - phase)
    )
    f = 1 + grooves * fine * smooth(0.002, 0.14, t[:, None]) * (1 - smooth(0.91, 1.01, t[:, None]))
    v = (
        p[:, None, :]
        + W[:, None, :] * (r * s * f)[..., None]
        + N[:, None, :] * (d * c * f)[..., None]
    )
    col = color(t[:, None], a[None, :], fine)
    return solid(v, col)


def mantle(game):
    copper = lambda t, a, q: grad(
        0.48 + 0.18 * np.sin(t * 5) + 0.24 * q + 0.13 * np.cos(a) - 0.22 * t,
        0,
        "4b2826",
        0.35,
        "713822",
        0.60,
        "9c5135",
        0.84,
        "bd7050",
        1,
        "c88668",
    )
    slate = lambda t, a, q: grad(
        0.45 + 0.22 * q + 0.16 * np.cos(a) - 0.12 * t,
        0,
        "171921",
        0.44,
        "272934",
        0.84,
        "414451",
        1,
        "535260",
    )
    locks = [
        (
            "temple_high",
            [
                (70, 1322, -449),
                (111, 1302, -481),
                (137, 1255, -522),
                (153, 1201, -547),
                (184, 1149, -519),
                (201, 1106, -457),
            ],
            [(3, 3), (22, 12), (28, 17), (27, 20), (24, 15), (0.9, 0.8)],
            copper,
        ),
        (
            "temple_low",
            [
                (117, 1252, -483),
                (148, 1201, -496),
                (166, 1144, -504),
                (187, 1087, -492),
                (211, 1032, -422),
            ],
            [(4, 5), (28, 27), (33, 25), (23, 18), (0.9, 0.8)],
            copper,
        ),
        (
            "cheek",
            [
                (134, 1144, -495),
                (146, 1098, -525),
                (150, 1023, -576),
                (141, 953, -605),
                (151, 890, -587),
                (166, 820, -565),
                (158, 761, -548),
                (135, 716, -531),
            ],
            [(4, 6), (25, 21), (42, 34), (45, 38), (53, 35), (50, 31), (31, 22), (0.65, 0.61)],
            copper,
        ),
        (
            "cheek_outer",
            [
                (160, 1112, -485),
                (179, 1048, -514),
                (190, 983, -521),
                (180, 929, -530),
                (199, 858, -502),
                (189, 805, -486),
            ],
            [(3, 4), (28, 25), (32, 29), (39, 31), (21, 20), (0.9, 0.7)],
            copper,
        ),
        (
            "chin",
            [
                (38, 952, -656),
                (46, 918, -661),
                (41, 880, -653),
                (32, 851, -636),
                (40, 821, -609),
                (37, 810, -599),
            ],
            [(3, 3), (30, 14), (38, 21), (28, 17), (13, 10), (0.7, 0.6)],
            slate,
        ),
    ]
    for idx, (name, path, rad, pal) in enumerate(locks):
        for side, sgn in [("R", 1), ("L", -1)]:
            rng = np.random.default_rng(SEED + 19 * idx + (side == "L") * 101)
            P = np.asarray(path, dtype=float)
            P[:, 0] = 0.95 * P[:, 0] + rng.normal(0, 2.8, len(P))
            P[:, 2] += rng.normal(0, 3.5, len(P))
            if name == "cheek":
                P[-1, 1] += 0 if side == "R" else 11
            m, n = (12, 14) if game else (24, 26)
            if game and name == "chin":
                m, n = 16, 18
            T = ribbon(
                P, rad, [1, 0, 0.06], m, n, pal, phase=rng.random() * 6, grooves=0.17, twist=1.7
            )
            yield f"face_{side}_{name}", "fur", T if sgn > 0 else mirror(T)
            # Splayed lower wisps originate buried in a larger swept volume.
            count = (
                (2 if game else 7)
                if name in ("cheek", "temple_high", "cheek_outer", "chin")
                else (1 if game else 5)
            )
            bits = []
            center = PchipInterpolator(np.linspace(0, 1, len(P)), P, axis=0)
            widths = PchipInterpolator(np.linspace(0, 1, len(P)), np.asarray(rad), axis=0)
            for j in range(count):
                t0 = rng.uniform(0.06, 0.63)
                t1 = min(1.0, t0 + rng.uniform(0.35, 0.67))
                tt = np.linspace(t0, t1, 6)
                pin = center(tt).copy()
                rr = widths(tt)
                a = np.linspace(-1.22, 1.22, count)[j] + rng.uniform(-0.14, 0.14)
                pin[:, 0] += rr[:, 0] * np.sin(a + np.linspace(0, rng.uniform(-0.35, 0.35), 6))
                pin[:, 2] -= rr[:, 1] * np.cos(a) * np.array([0.52, 0.86, 1.04, 1.08, 1.03, 0.89])
                pin[-2:, 0] += rng.uniform(-8, 9) * np.array([0.55, 1])
                pin[-1, 1] -= rng.uniform(6, 19) if t1 < 0.93 else rng.uniform(-10, 3)
                scale = rng.uniform(5, 10) * (1.35 if name == "cheek" else 1)
                rad2 = (
                    np.array(
                        [
                            [0.11, 0.12],
                            [0.79, 0.52],
                            [1, 0.64],
                            [0.76, 0.51],
                            [0.47, 0.36],
                            [0.045, 0.042],
                        ]
                    )
                    * scale
                )
                colshift = rng.uniform(0.76, 1.13)
                bits.append(
                    ribbon(
                        pin,
                        rad2,
                        [1, 0, 0.03],
                        6 if game else 10,
                        6 if game else 9,
                        lambda t, a, q: pal(t * 0.38 + t0 * 0.8, a, q) * colshift,
                        phase=j * 0.47,
                        grooves=0.12,
                        twist=rng.uniform(-3, 3),
                    )
                )
            T = np.concatenate(bits)
            yield f"face_{side}_{name}_wisps", "fur", T if sgn > 0 else mirror(T)


def eye(game):
    # Almond around the iris: collapsed canthi, smooth convex corneal relief.
    m, n = (8, 22) if game else (19, 42)
    q = np.linspace(0.016, 1, m)
    s, c = ring(n).T
    r = q[:, None]
    x = 67 + 19.1 * r * c
    y = 1120 - 1.8 * r * c + 7.8 * r * s * (0.78 + 0.22 * abs(s))
    z = -609.7 - 13.6 * np.sqrt(np.maximum(0, 1 - 0.82 * r * r)) + 2.75 * r * c
    ix = x - 65.8
    iy = y - 1120.3
    iris = np.sqrt(ix * ix + iy * iy)
    a = np.arctan2(iy, ix)
    light = (
        0.47
        + 0.23 * np.sin(a * 17 + 0.7 * np.sin(a * 7))
        + 0.10 * np.cos(a * 29)
        + 0.08 * np.sin(iris * 4)
    )
    turquoise = grad(light, 0, "15373a", 0.45, "3b8790", 0.82, "6bb4ba", 1, "9bd2ca")
    turquoise *= (0.64 + 0.36 * (1 - G((iris - 6.1) / 0.68)))[..., None]
    col = np.broadcast_to(rgb("292321"), (*x.shape, 3)).copy()
    col += (turquoise - col) * (1 - smooth(5.8, 6.6, iris))[..., None]
    col += (rgb("080d13") - col) * (
        1 - smooth(2.6, 3.06, np.sqrt((ix * 1.06) ** 2 + (iy * 0.94) ** 2))
    )[..., None]
    # Return around behind the socket, leaving a watertight colored body.
    p = np.stack((x, y, z), -1)
    p = np.concatenate(
        (
            p,
            p[-1:] + [0, 0, 9.0],
            p[-1:] * [0.82, 0.84, 1] + [12.06, 179.2, 17],
            p[-1:] * [0.08, 0.08, 1] + [61.64, 1030.4, 19],
        )
    )
    k = np.vstack((col.reshape((-1, 3)), np.tile(rgb("17191a"), (3 * n, 1)))).reshape(p.shape)
    return solid(p, k)


def corneal_depth(T, x, y):
    """Front mesh hit at an eye-plane coordinate, used to seat the reflection."""
    A, B, C = T[:, :, :3].transpose(1, 0, 2)
    U, V = B - A, C - A
    X, Y = x - A[:, 0], y - A[:, 1]
    det = U[:, 0] * V[:, 1] - U[:, 1] * V[:, 0]
    im = np.flatnonzero(abs(det) > 1e-10)
    u = (X[im] * V[im, 1] - Y[im] * V[im, 0]) / det[im]
    v = (U[im, 0] * Y[im] - U[im, 1] * X[im]) / det[im]
    keep = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return float((A[im, 2] + u * U[im, 2] + v * V[im, 2])[keep].min())


def lid(game, dermal_shell):
    p = np.unique(dermal_shell[:, :, :3].reshape(-1, 3), axis=0)
    zone = (p[:, 2] < -546) & (p[:, 1] > 1065) & (p[:, 1] < 1178) & (p[:, 0] > 18) & (p[:, 0] < 121)
    q = p[zone]
    skin = LinearNDInterpolator(q[:, :2], q[:, 2], fill_value=-603)
    s, c = ring(24 if game else 56).T
    v = []
    tone = []
    for r, depth, draft in [
        (1.00, 3.6, 0),
        (0.87, -1.25, 0),
        (0.94, -3.2, 0),
        (1.08, -2.5, 0.12),
        (1.27, -1.1, 0.39),
        (1.62, 1.73, 1),
        (1.44, 7.3, 0.90),
        (1.12, 8.5, 0.23),
    ]:
        x = 67 + 19.1 * r * c
        y = (
            1120
            - 1.8 * r * c
            + (7.8 + 6 * np.maximum(s, 0) * (r - 1)) * r * s * (0.78 + 0.22 * abs(s))
        )
        liner = (
            -609.7 - 13.6 * np.sqrt(np.maximum(0.07, 1 - 0.82 * min(r, 1.05) ** 2)) + 2.75 * r * c
        )
        z = liner + (skin(x, y) - liner) * draft + depth - 1.26 * np.maximum(s, 0) * (1 - draft)
        v.append(np.stack((x, y, z), -1))
        tone.append(
            grad(
                0.49 + 0.09 * s + 0.18 * smooth(0.92, 1.50, r) + 0.06 * np.sin(13 * c),
                0,
                "211a1b",
                0.48,
                "382f2c",
                1,
                "554941",
            )
        )
    # Ring shape is topologically a torus: the eye opening cannot be capped.
    return torus(np.asarray(v), np.asarray(tone))


def torus(v, tint):
    m, n = v.shape[:2]
    f = np.asarray(sum((bridge(k * n, ((k + 1) % m) * n, n) for k in range(m)), []))
    p = v.reshape(-1, 3)
    t = p[f] - p.mean(0)
    if np.einsum("ij,ij->i", np.cross(t[:, 1], t[:, 2]), t[:, 0]).sum() < 0:
        f = f[:, ::-1]
    a, b, c = p[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    N = np.zeros_like(p)
    for j in range(3):
        np.add.at(N, f[:, j], cross)
    T = surface(p, f, tint.reshape(-1, 3), unit(N))
    bad = np.einsum("ijk,ik->ij", T[:, :, 3:6], unit(cross)) <= 0.003
    T[:, :, 3:6] = np.where(bad[:, :, None], unit(cross)[:, None, :], T[:, :, 3:6])
    return T


def ear(game):
    # Helix, folded antihelix, concha and tragus, made from one molded shell.
    m, n = (11, 20) if game else (21, 40)
    rows = [
        (0.06, -12),
        (0.22, -10),
        (0.40, -5),
        (0.58, 4),
        (0.69, 10),
        (0.81, 6),
        (0.92, 14),
        (1.0, 10),
        (0.96, 1),
        (0.73, -10),
        (0.37, -17),
        (0.05, -18),
    ]
    r, h = profile(rows, m)[:, :, None]
    s, c = ring(n).T
    H = h + (4.4 * G((s + 0.27) / 0.24) * G((c + 0.91) / 0.3)) * G((r - 0.54) / 0.18)
    H += 1.6 * np.sin(2 * np.arctan2(s, c)) * r
    side = unit([0.53, 0, 0.85])
    normal = unit([0.85, 0, -0.53])
    up = unit([-0.14, 1, 0.08])
    p = (
        np.array([184, 1135, -509])
        + r[..., None] * (19 * c[None, :, None] * side + 31 * s[None, :, None] * up)
        + H[..., None] * normal
    )
    tone = 0.43 + 0.17 * np.sin(s * 4) - 0.36 * G((r - 0.22) / 0.27) + 0.21 * G((H - 10) / 6)
    return solid(p, grad(tone, 0, "171418", 0.44, "382b29", 1, "655044"))


def oval(p, r, game, color, hi=1, seat=None):
    m, n = (6, 10) if game else (8 * hi, 14 * hi)
    t = np.linspace(-np.pi / 2 + 0.018, np.pi / 2 - 0.018, m)
    s, c = ring(n).T
    v = (
        np.stack(
            np.broadcast_arrays(
                np.cos(t[:, None]) * s, np.sin(t[:, None]), -np.cos(t[:, None]) * c
            ),
            -1,
        )
        * r
        + p
    )
    if seat is not None:
        v[:, :, 2] += np.array(
            [corneal_depth(seat, x, y) for x, y in v[:, :, :2].reshape(-1, 2)]
        ).reshape(m, n)
    col = grad(
        np.broadcast_to(0.49 + 0.19 * np.sin(t[:, None]) + 0.13 * c[None, :], v.shape[:2]), *color
    )
    return solid(v, col)


def arches(upper, game):
    # Front-to-back arch curve behind the lip edge. Lower arcade sits further
    # inward in bind, so canine crowns pass outside their antagonists.
    n = 15 if game else 32
    u = np.linspace(-1, 1, n)
    y = (982 if upper else 952) - 9 * u * u
    z = (-664 if upper else -642) + 113 * abs(u) ** 2.7
    w = (83 if upper else 75) * u
    span = 16 * (1 - 0.43 * abs(u))
    return ribbon(
        np.c_[w, y, z],
        np.c_[span, span * 0.54],
        [0, 1, 0],
        n,
        8 if game else 15,
        lambda t, a, q: grad(
            0.41 + 0.2 * q + 0.10 * np.sin(24 * t) + 0.12 * np.cos(a),
            0,
            "3f2b2d",
            0.5,
            "72504a",
            1,
            "92645a",
        ),
        grooves=0.09,
        twist=2.0,
    )


def teeth(upper, game):
    enamel = (0, "8e6d4d", 0.50, "c1a67c", 1, "f0d9a9")

    def tint(t, a, q):
        tone = smooth(0, 0.38, t) * 0.26 + 0.39 - 0.15 * t**5 + 0.13 * np.cos(a) + q * 0.12
        return grad(tone, *enamel)

    bits = []
    for side in (-1, 1):
        for j, (x, w, l) in enumerate(
            [(10, 10, 24), (30, 9.8, 23), (51, 9.6, 24), (72, 12.4, 48)]
            if upper
            else [(8, 8, 13), (25, 8.3, 13), (43, 8.8, 14), (63, 11, 32)]
        ):
            fang = j == 3
            z = (-680 + (x / 74) ** 3 * 34) if upper else (-650 + (x / 71) ** 3 * 36)
            y = (987 if upper else 946) - 0.082 * x
            s = -1 if upper else 1
            p = np.array(
                [
                    [side * x, y, z],
                    [side * (x - 0.9), y + l * s * 0.22, z - 2],
                    [side * (x - 1.5), y + l * s * 0.50, z - 2.5],
                    [
                        side * (x - (4.6 if fang else 0.75)),
                        y + l * s * 0.80,
                        z + (3.4 if fang else -1.9),
                    ],
                    [side * (x - (8 if fang else 0)), y + l * s, z + (9 if fang else -0.7)],
                ]
            )
            scale = np.array([0.50, 0.91, 1, 0.57 if fang else 0.94, 0.042 if fang else 0.78]) * w
            bits.append(
                ribbon(
                    p,
                    np.c_[scale, scale * (0.71 if fang else 0.47)],
                    [1, 0, 0],
                    8 if game else 14,
                    8 if game else 16,
                    tint,
                    phase=j,
                    grooves=0.10,
                )
            )
        # Four individually formed postcanine crushing surfaces per side.
        for j in range(4):
            p = np.array(
                [
                    (79 if upper else 67) * side + (j * 2.1) * side,
                    (975 if upper else 952) - 1.4 * j,
                    (-624 if upper else -611) + 24 * j,
                ]
            )
            s = -1 if upper else 1
            r = np.array([9.6, 9.2, 12.4]) * (1 - 0.035 * j)
            bits.append(oval(p + [0, 3 * s, 0], r, game, enamel))
    return np.concatenate(bits)


def tongue(game):
    path = [
        (0, 958, -481),
        (0, 950, -508),
        (-1.2, 949, -550),
        (-3, 951, -593),
        (-1, 953, -627),
        (1, 950, -644),
    ]
    rad = [(7, 7), (30, 13), (42, 15), (40, 13), (31, 10), (3, 2)]
    m, n = (13, 16) if game else (29, 36)
    t = np.linspace(0, 1, m)
    p = profile(path, m, t).T
    w, h = profile(rad, m, t)[:, :, None]
    s, c = ring(n).T
    x = p[:, 0, None] + w * s
    y = (
        p[:, 1, None]
        + h * c
        - 2.5 * G(x / 3.6) * smooth(0.22, 0.66, c) * G((t[:, None] - 0.58) / 0.36)
    )
    y += 0.49 * np.sin(2.05 * x + t[:, None] * 75) * np.sin(t[:, None] * 142) * smooth(0.2, 0.8, c)
    z = np.broadcast_to(p[:, 2, None], y.shape)
    tint = (
        0.37
        + 0.21 * c
        + 0.14 * t[:, None]
        + 0.074 * np.sin(x * 0.63 + t[:, None] * 33)
        + 0.053 * np.sin(x * 1.86 - t[:, None] * 65)
    )
    return solid(
        np.stack((x, y, z), -1),
        grad(tint, 0, "40262a", 0.44, "835150", 0.77, "a56864", 1, "b37a70"),
    )


def _parts(game):
    yield "face_skull", "fur", skull(game)
    upper_skin = maxilla(game)
    yield "face_maxilla", "skin", upper_skin
    yield "face_mandible", "skin", mandible(game)
    center = [(0, 949, -654), (-2, 913, -673), (-1, 871, -650), (-5, 836, -623), (-8, 801, -591)]
    rad = [(4, 4), (35, 11), (50, 16), (35, 15), (0.8, 0.8)]
    yield (
        "face_chin_ridge",
        "fur",
        ribbon(
            center,
            rad,
            [1, 0, -0.12],
            12 if game else 27,
            16 if game else 28,
            lambda t, a, q: grad(
                0.41 + 0.22 * q + 0.09 * np.cos(a), 0, "1b1a20", 0.40, "292932", 1, "46454b"
            ),
            grooves=0.23,
            twist=2.7,
        ),
    )
    yield from mantle(game)
    iris = eye(game)
    lid_shell = lid(game, upper_skin)
    ear_shell = ear(game)
    # Embed the luminous cap into each LOD's real corneal surface, not into
    # a nominal sphere (the Game proof uses a coarser, slightly flatter mesh).
    glint_x, glint_y = 63.6, 1123.9
    glint = oval(
        np.array([glint_x, glint_y, 0.09]),
        np.array([1.07, 0.85, 0.44]),
        game,
        (0, "c8d7d8", 1, "f3f5ea"),
        seat=iris,
    )
    for side in ("R", "L"):
        for name, mat, T in [
            ("eye", "eye", iris),
            ("lid", "skin", lid_shell),
            ("ear", "skin", ear_shell),
            ("catchlight", "glint", glint),
        ]:
            yield f"face_{side}_{name}", mat, T if side == "R" else mirror(T)
    corner = ribbon(
        [(100, 1006, -601), (104, 988, -610), (108, 969, -614), (106, 951, -618), (97, 935, -615)],
        [(3, 3), (9, 9), (12, 11), (9, 8), (3, 3)],
        [1, 0, 0],
        12 if game else 23,
        10 if game else 17,
        lambda t, a, q: grad(
            0.32 + 0.19 * np.cos(a) + 0.12 * q, 0, "22191c", 0.5, "413432", 1, "55443b"
        ),
        grooves=0.06,
    )
    yield "face_R_commissure", "skin", corner
    yield "face_L_commissure", "skin", mirror(corner)
    yield (
        "face_throat",
        "matte",
        oval(np.array([0, 966, -475]), np.array([80, 35, 39]), game, (0, "0f090c", 1, "25191d"), 2),
    )
    yield (
        "face_palate",
        "matte",
        oval(np.array([0, 990, -563]), np.array([67, 13, 82]), game, (0, "27181d", 1, "493137"), 2),
    )
    yield "face_tongue", "skin", tongue(game)
    for upper in (True, False):
        name = "upper" if upper else "lower"
        yield f"face_{name}_gingiva", "skin", arches(upper, game)
        yield f"face_{name}_teeth", "nail", teeth(upper, game)


@lru_cache(maxsize=2)
def _cache(game):
    parts = tuple(_parts(game))
    for _, _, T in parts:
        T.flags.writeable = False
    return parts


def parts(game=False):
    """Yield independent copies of the reusable source mesh, in bind space."""
    for name, mat, T in _cache(bool(game)):
        yield name, mat, T.copy()


def weights(name, p):
    """Head rigid; jaw and oral payload with a local masseter/throat blend."""
    p = np.asarray(p)
    x, y, z = p.T
    if name in ("face_lower_gingiva", "face_lower_teeth", "face_tongue") or "_chin" in name:
        return {"jaw": 1.0}
    if name == "face_mandible":
        j = 1 - smooth(-490, -414, z) * smooth(961, 991, y) * 0.68
    elif name == "face_throat":
        j = 1 - smooth(949, 987, y)
    elif name.endswith("_commissure"):
        j = 1 - smooth(947, 999, y)
    elif "_cheek" in name:
        j = 0.34 * (1 - smooth(122, 186, abs(x))) * (1 - smooth(933, 1055, y)) * smooth(724, 803, y)
    else:
        return {"head": 1.0}
    return {"head": 1.0 - j, "jaw": j}
