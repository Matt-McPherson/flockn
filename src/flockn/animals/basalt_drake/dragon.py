"""Basalt Drake, natural history master. One construction unit = 5 mm."""

from math import cos, pi, sin

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from flockn.anatomy import join, mix, rgb, ring, shell, smooth, unit

SEED = 1871
X, Y, Z = np.eye(3)


def V(*v):
    return np.array(v, dtype=float)


SIDE = [("L", -1), ("R", 1)]
SHOULDER = V(57, 234, -102)
ELBOW = V(278, 312, 2)
WRIST = V(567, 340, -185)
SCALE = 0.005

# Skull seat, cervical curve, sternum, ribs, flank, pelvis and whip tail.
TABLE = np.array(
    [
        (0, 317, -413, 42, 34),
        (0, 315, -365, 46, 42),
        (0, 309, -323, 53, 47),
        (0, 300, -289, 54, 50),
        (0, 285, -255, 57, 56),
        (0, 259, -222, 61, 62),
        (0, 234, -191, 68, 71),
        (0, 210, -156, 76, 79),
        (0, 196, -117, 88, 83),
        (0, 192, -67, 91, 79),
        (0, 192, -13, 86, 73),
        (0, 198, 41, 73, 61),
        (0, 200, 87, 63, 53),
        (0, 199, 129, 65, 56),
        (0, 193, 178, 74, 62),
        (0, 183, 225, 68, 60),
        (0, 169, 276, 56, 53),
        (0, 151, 328, 48, 46),
        (-2, 132, 390, 41, 39),
        (-9, 111, 453, 35, 34),
        (-20, 94, 517, 29, 28),
        (-36, 81, 586, 24, 22),
        (-59, 72, 658, 19, 18),
        (-87, 66, 731, 15, 15),
        (-109, 65, 804, 12.5, 12),
        (-120, 67, 877, 10, 10),
        (-118, 70, 949, 8.7, 8),
        (-90, 73, 1015, 7, 6.6),
        (-40, 72, 1070, 5, 4.8),
        (26, 66, 1109, 3.8, 3.4),
        (93, 52, 1126, 1.6, 1.45),
        (124, 42, 1124, 0.18, 0.18),
    ],
    float,
)
shape = CubicSpline(np.arange(len(TABLE)), TABLE, axis=0)
deriv = shape.derivative()


def basis(k):
    values = shape(k)
    t = unit(deriv(k)[..., :3])
    u = unit(np.cross(Y, t))
    v = np.cross(t, u)
    return values[..., :3], u, v, t, values[..., 3], values[..., 4]


def torso(k, a):
    # A pair of paraspinal tendons, rucked throat skin and an oblique rib cage.
    o, u, v, t, w, h = basis(k)
    l = np.sin(a)
    b = np.cos(a)
    neck = smooth(8, 4, k)
    ribs = smooth(7, 9, k) * smooth(13, 11, k)
    stripes = np.sin(13 * k - 3 * b + 1.2 * l + 0.6 * np.sin(5 * a))
    folds = (0.009 + 0.027 * neck) * np.maximum(
        0, np.cos(18 * k + 3 * b + 1.6 * l + np.sin(6 * a))
    ) ** 3
    crest = 0.075 * np.exp(-(((abs(l) - 0.23) / 0.135) ** 2)) * smooth(0.46, 0.9, b)
    delta = 1 + crest + 0.015 * stripes * ribs + 0.012 * np.cos(9 * a + 0.9 * k) + folds
    x = l * w * delta * (1 - 0.065 * b + 0.041 * np.cos(k * 0.8))
    y = b * h * delta * (1 + 0.065 * smooth(0.0, -0.72, b) * ribs)
    pos = o + u * x[..., None] + v * y[..., None]
    n = unit(u * (l * h)[..., None] + v * (b * w)[..., None])
    return pos, n, t


def core():
    k = np.linspace(0.0, len(TABLE) - 1, 255)[:, None]
    a = pi / 2 - np.linspace(0.0, 2 * pi, 48, endpoint=False)[None, :]
    b = np.cos(a)
    l = np.sin(a)
    o, n, t = torso(k, a)
    stone = mix(rgb("4c453d"), rgb("393a3b"), smooth(-0.56, 0.62, b))
    tone = mix(stone, rgb("90755a"), smooth(-0.24, -0.89, b))
    var = (
        0.96
        + 0.073 * np.sin(4.8 * k + 3 * b + 0.75 * np.sin(7 * a))
        + 0.052 * np.cos(6.2 * k - 7 * a)
        + 0.04 * np.sin(k * 13.9 + 8 * l)
    )
    var -= 0.16 * np.maximum(0, np.cos(3.85 * k + 3 * b + l)) ** 4 * smooth(-0.55, 0.13, b)
    return shell(o, tone * var[..., None])


def horn(start, end, base, tint="61564b", bend=Y, n=8, sharp=0.08):
    # A fluted, worn keratin cone; the center ridge of each spine bends aft.
    p = np.array(
        [
            start + (end - start) * k + bend * (base * 0.47 * np.sin(k * pi))
            for k in (0.0, 0.17, 0.29, 0.50, 0.74, 0.9, 1.0)
        ]
    )
    t = unit(np.gradient(p, axis=0))
    up = Y if abs(t[2, 1]) < 0.85 else Z
    u = unit(np.cross(up, t))
    v = np.cross(t, u)
    a, b = ring(n).T
    ridges = 1 + 0.09 * np.sin(np.arange(n) * 2.87)
    r = np.array([0.76, 1, 0.92, 0.66, 0.36, 0.17, sharp]) * base
    rows = p[:, None, :] + (r[:, None, None] * ridges[None, :, None]) * (
        a[None, :, None] * u[:, None, :] * 0.74 + b[None, :, None] * v[:, None, :]
    )
    col = mix(rgb(tint), rgb("b59c76"), np.array([0.0, 0.0, 0.025, 0.08, 0.28, 0.52, 0.82]))
    factors = np.array([0.52, 0.71, 0.85, 0.89, 0.91, 1.0, 1.05])[:, None] * (
        0.98 + 0.11 * b + 0.1 * a
    )
    return shell(rows, col[:, None, :] * factors[..., None])


def scale_plate(o, n, long, w, h, relief, color, skew, detail=9):
    # Diamond scutes emerging from a recessed rim. Asymmetric rear point, raised keel.
    along = unit(long - n * (long @ n))
    across = np.cross(along, n)
    u, v = ring(detail).T
    outside = np.outer(w * u * (1 - 0.27 * v), across) + np.outer(h * (v + 0.12 + 0.09 * u), along)
    outside += np.outer(w * skew * v, across)
    ridge = relief * (0.18 + np.maximum(0, v) * 0.55 - 0.33 * u**2)
    rows = [
        o + 0.74 * outside - 1.35 * relief * n,
        o + outside + np.outer(ridge, n),
        o + 0.82 * outside + np.outer(ridge * 0.7 + 0.39 * relief, n),
        o + 0.32 * outside + np.outer(relief * (0.91 + 0.14 * v), n),
    ]
    c = np.asarray(color)
    factors = [0.62 + 0.06 * v, 0.68 + 0.2 * v, 0.98 + 0.14 * v, 1.11 + 0.10 * u + 0.08 * v]
    return shell(rows, np.array(factors)[:, :, None] * c[None, None, :])


def coat():
    rng = np.random.default_rng(SEED)
    bits = []
    for side in (-1, 1):
        for row, (ang, step, until) in enumerate(
            [(0.235, 1.0, 29), (0.56, 0.94, 26), (0.94, 1.11, 23), (1.25, 1.29, 16)]
        ):
            k = 1.35 + 0.37 * row
            while k < until:
                radius = shape(k)[3]
                delta = (
                    step
                    * np.clip(0.46 * radius / np.linalg.norm(deriv(k)[:3]), 0.27, 0.73)
                    * rng.uniform(0.88, 1.17)
                )
                k += delta
                if row > 1 and (6.8 < k < 10 or 12.9 < k < 16 or 10 < k < 12 and row == 3):
                    continue
                a = (ang + rng.uniform(-0.083, 0.083)) * side
                o, n, t = torso(k, a)
                s = radius * rng.uniform(0.82, 1.09)
                width = s * [0.247, 0.23, 0.19, 0.134][row]
                depth = delta * np.linalg.norm(deriv(k)[:3]) * 0.77
                r = s * [0.121, 0.111, 0.085, 0.067][row]
                col = mix(rgb("3e3936"), rgb("70685e"), rng.uniform(0.02, 0.85)) * (
                    1.0 + 0.08 * np.sin(k * 3.2)
                )
                bits.append(
                    scale_plate(
                        o - 0.22 * r * n,
                        n,
                        t - 0.28 * Y,
                        width,
                        depth,
                        r,
                        col,
                        side * rng.uniform(0.05, 0.47),
                        8,
                    )
                )
    return join(bits)


def fins():
    rng = np.random.default_rng(324)
    k = 1.38
    while k < 29.6:
        w = shape(k)[3]
        k += np.clip(0.63 * w / np.linalg.norm(deriv(k)[:3]), 0.39, 0.79) * rng.uniform(0.86, 1.1)
        rise = (
            w * 0.52 * rng.uniform(0.65, 1.14) * (1 - 0.42 * smooth(7, 10, k) * smooth(14, 11, k))
        )
        pieces = []
        for sign in (-1, 1):
            a = sign * 0.118
            here = k + (0.14 if sign < 0 else 0)
            o, n, t = torso(here, a)
            h = rise * rng.uniform(0.72, 1.22)
            pieces.append(
                horn(
                    o - n * (0.11 * w),
                    o + n * h + t * (0.49 * w) + X * sign * h * 0.19,
                    0.208 * w,
                    "4a4641",
                    n,
                    10,
                )
            )
            if here < 8 or (14 < here < 19 and rng.random() < 0.38):
                o, n, t = torso(here, sign * 0.76)
                pieces.append(
                    horn(o - 0.1 * w * n, o + n * h * 0.54 + t * w * 0.49, 0.156 * w, "625a4f", n)
                )
        yield round(k, 5), join(pieces)


def muscle(rows, axis=X, n=24, density=3):
    # Tangent-aligned muscular sweeps with grouped tendons on the forearms and wrists.
    curve = PchipInterpolator(np.arange(len(rows)), rows, axis=0)
    k = np.linspace(0, len(rows) - 1, (len(rows) - 1) * density + 1)
    D = curve(k)
    T = unit(curve.derivative()(k)[:, :3])
    if axis is X:
        T = unit(gaussian_filter1d(T, density * 1.5, axis=0) * 0.70 - Y * 0.30)
        T = unit(
            T
            + (1.0 - smooth(0, 1.9, k))[:, None] * (-Y) * 0.25
            - smooth(10.0, 12.7, k)[:, None] * Y * 1.9
        )
    U = unit(axis - T * (T @ axis)[:, None])
    W = np.cross(T, U)
    a, b = ring(n).T
    offset = k[:, None] * 0.43
    angle = np.arange(n)[None, :] * 2 * pi / n
    ridges = 1 + 0.038 * np.sin(5 * angle + offset) + 0.024 * np.cos(8 * angle - offset)
    pos = (
        D[:, None, :3]
        + (
            U[:, None, :] * a[None, :, None] * D[:, None, 3:4]
            + W[:, None, :] * b[None, :, None] * D[:, None, 4:5]
        )
        * ridges[:, :, None]
    )
    var = (0.94 + 0.1 * a - 0.1 * b) * D[:, 5:6] * (ridges**1.45)
    return shell(pos, var[:, :, None] * rgb("554f47"))


def limbs(hind):
    # Creatures stalk on splayed toes. Elbows back, stifles forward, hocks high.
    if hind:
        rows = [
            (41, 226, 203, 26, 29, 0.7),
            (62, 211, 205, 45, 57, 0.92),
            (82, 187, 194, 54, 68, 1.04),
            (104, 165, 176, 52, 61, 0.96),
            (120, 149, 166, 45, 47, 0.95),
            (131, 141, 171, 38, 39, 0.86),
            (139, 131, 193, 35, 38, 0.98),
            (142, 115, 229, 32, 31, 0.93),
            (145, 98, 264, 26, 24, 0.83),
            (146, 85, 283, 23, 21, 0.96),
            (145, 73, 291, 22, 22, 0.75),
            (145, 53, 298, 21, 20, 0.92),
            (148, 32, 294, 23, 23, 0.9),
            (149, 19, 287, 29, 28, 0.7),
        ]
    else:
        rows = [
            (49, 221, -142, 27, 31, 0.78),
            (72, 206, -138, 41, 45, 0.86),
            (97, 187, -124, 50, 52, 1.01),
            (123, 175, -96, 46, 49, 0.90),
            (148, 163, -65, 39, 39, 1.09),
            (162, 155, -44, 34, 34, 0.88),
            (171, 145, -38, 31, 31, 0.82),
            (177, 129, -41, 32, 32, 1.05),
            (184, 108, -55, 33, 34, 1.06),
            (192, 84, -71, 30, 31, 0.89),
            (199, 59, -86, 25, 25, 0.92),
            (204, 42, -95, 23, 23, 0.81),
            (207, 31, -104, 26, 26, 0.9),
            (209, 18, -112, 30, 27, 0.78),
        ]
    body = muscle(rows)
    # Conform larger plates to sampled limb surface rather than an ellipsoid.
    rng = np.random.default_rng(SEED + int(hind))
    badges = []
    curve = PchipInterpolator(np.arange(len(rows)), rows, axis=0)

    def frame(k):
        ts = np.arange(0, 13.01, 1.0 / 3.0)
        T = unit(curve.derivative()(ts)[:, :3])
        T = unit(gaussian_filter1d(T, 4.5, axis=0) * 0.70 - Y * 0.30)
        return unit(
            np.array([np.interp(k, ts, col) for col in T.T])
            - Y * (0.25 * (1.0 - smooth(0, 1.9, k)) + 1.9 * smooth(10.0, 12.7, k))
        )

    for k in np.arange(1.1, 12, 0.62):
        o = curve(k)
        d = frame(k)
        u = unit(X - d * d[0])
        v = np.cross(d, u)
        for i in range(-2, 3):
            if rng.random() < 0.25 or (4.5 < k < 8.0 and i > 0):
                continue
            t = i * 0.405 + rng.uniform(-0.19, 0.19)
            n = u * cos(t) + v * sin(t)
            at = o[:3] + u * o[3] * cos(t) + v * o[4] * sin(t)
            r = o[3] * rng.uniform(0.12, 0.239)
            badges.append(
                scale_plate(
                    at - 0.07 * o[3] * n,
                    n,
                    d + 0.29 * Z,
                    r,
                    r * 1.52,
                    r * 0.47,
                    rgb("605b54") * rng.uniform(0.75, 1.1),
                    0.12,
                    7,
                )
            )
    x, _, z, *_ = rows[-1]
    base = V(x, 0, z)
    toe = []
    talons = []
    a, b = ring(18).T
    toe.append(
        shell(
            [
                base + V(0, h, f) + np.outer(a * rx, X) - np.outer(b * rz, Z)
                for h, f, rx, rz in [
                    (0, -11, 30, 32),
                    (4, -10, 35, 40),
                    (13, -11, 36, 42),
                    (21, -9, 33, 36),
                    (31, -2, 25, 25),
                    (38, 2, 16, 15),
                ]
            ],
            np.array(
                [rgb(c) for c in ["332e29", "3b3732", "544c40", "4e463f", "493f36", "484239"]]
            )[:, None, :],
        )
    )
    for i, (j, length) in enumerate([(-1.5, 52), (-0.5, 72), (0.50, 68), (1.5, 56)]):
        root = base + X * (j * 15) - 4 * Z
        forward = unit(V(0.38 * j, 0, -1))
        p = []
        for t, y, r, hue in [
            (-0.08, 17, 10, 0.7),
            (0.15, 16, 13, 0.79),
            (0.35, 13, 12, 0.85),
            (0.55, 10, 10, 0.97),
            (0.69, 11, 11, 0.9),
            (0.8, 9, 9, 0.85),
            (0.91, 10, 9, 0.87),
            (1.0, 10, 7, 0.61),
        ]:
            loc = root + forward * length * t + Y * y
            p.append((*loc, r, r, hue))
        toe.append(muscle(p, Y, n=12, density=2))
        for t in (0.47, 0.66, 0.83, 0.92):
            loc = root + forward * length * t + Y * (21 if t < 0.7 else 18)
            toe.append(
                scale_plate(loc - 2 * Y, Y, forward, 10 - t * 2, 6, 3.27, rgb("756750"), 0.05, 7)
            )
        tip = root + forward * length + Y * 11
        talons.append(
            horn(
                tip - 6 * forward,
                tip + forward * (22 + (i % 2) * 3) - 10.38 * Y,
                9.2,
                "89715a",
                Y,
                10,
                0.045,
            )
        )
    pads = join(toe)
    pads[:, :, 1] = np.maximum(0, pads[:, :, 1])
    return {"leg": body, "scales": join(badges), "paws": pads, "claws": join(talons)}
