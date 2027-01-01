"""Lower jaw, oral floor, tongue and the teeth that show during a howl."""

import dog
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn import anatomy as a

# u, maximum half width in mm, then profile heights (v) for: oral floor,
# gum crest, inner lip, rim, dark-to-fur boundary, underside of chin.
MANDIBLE = np.array(
    [
        (26.8, 3.4, 115.3, 115.18, 115.24, 115.54, 115.9, 116.05),
        (27.4, 9.9, 115.1, 114.89, 114.73, 115.51, 116.25, 116.81),
        (28.8, 16.8, 114.9, 114.55, 114.47, 115.76, 116.83, 117.71),
        (31.0, 23.7, 114.7, 114.53, 114.57, 116.72, 118.05, 119.43),
        (34.0, 28.9, 114.3, 114.2, 114.52, 117.45, 118.91, 121.15),
        (38.0, 32.7, 113.8, 113.6, 114.23, 117.99, 119.31, 122.39),
        (42.0, 34.6, 113.4, 113.0, 113.54, 117.85, 119.15, 122.83),
        (46.0, 35.1, 112.7, 112.19, 112.84, 117.18, 118.35, 122.59),
        (51.0, 36.2, 111.9, 111.0, 111.83, 115.52, 116.79, 121.88),
        (56.0, 38.6, 110.9, 109.6, 109.22, 113.32, 114.76, 121.12),
        (60.0, 40.8, 109.7, 107.9, 106.36, 111.69, 113.07, 120.72),
        (64.0, 43.4, 108.3, 105.55, 103.07, 110.17, 111.93, 120.28),
        (69.0, 46.2, 106.1, 102.36, 100.29, 108.12, 110.82, 120.02),
        (75.0, 48.4, 103.7, 99.6, 97.27, 106.56, 110.14, 119.71),
        (80.0, 47.0, 101.0, 97.2, 95.8, 105.03, 108.24, 117.58),
        (85.0, 37.2, 99.4, 96.7, 96.2, 104.16, 107.63, 114.18),
        (89.0, 19.1, 100.1, 99.7, 100.4, 104.6, 106.9, 110.77),
        (90.0, 5.4, 103.6, 103.8, 104.1, 105.0, 105.61, 106.48),
    ]
)


def lower(game):
    # Smooth section ring around the jaw. The outer lip turns under the
    # maxillary overhang; the caudal oral wall rises behind the cheek.
    n = 24 if game else 56
    columns = PchipInterpolator(np.arange(len(MANDIBLE)), MANDIBLE)(
        np.linspace(0, len(MANDIBLE) - 1, 27 if game else 68)
    )
    u, w, v0, v1, v2, v3, v4, v6 = columns.T
    crop = a.smooth(29, 37, u) * a.smooth(80, 69, u)
    v5 = v4 * 0.36 + v6 * 0.64
    z = np.arange(7)
    half = np.stack([w * 0, w * 0.54, w * 0.84, w * 0.985, w, w * 0.71, w * 0], 1)
    ys = np.stack([v0, v1, v2, v3, v4, v5, v6], 1)
    seq = np.r_[z, z[-2:0:-1]]
    x = half[:, seq] * np.r_[np.ones(7), -np.ones(5)]
    # Reverse angular order into the positive-z shell convention.
    t = (-np.arange(n) * 12 / n) % 12

    def periodic(values):
        return CubicSpline(np.arange(13), np.c_[values, values[:, 0]], axis=1, bc_type="periodic")(
            t
        )

    X = periodic(x)
    V = periodic(ys[:, seq])
    T = np.abs((t + 6.0) % 12.0 - 6.0)[None, :]
    # Subtle shelf in the lower lip and fullness under the symphysis.
    X *= 1.0 + crop[:, None] * (
        0.036 * np.exp(-(((T - 3.14) / 0.23) ** 2)) - 0.045 * np.exp(-(((T - 3.73) / 0.36) ** 2))
    )
    V += 0.18 * crop[:, None] * np.exp(-(((T - 4.8) / 0.56) ** 2))
    V += 0.83 * a.smooth(34, 27, u)[:, None] + 0.93 * crop[:, None] * a.smooth(3.5, 5.8, T)
    X *= 1.0 - 0.054 * a.smooth(54.0, 68.0, u)[:, None]
    p = dog.at(u[:, None], V, X)
    tone = a.grad(
        T,
        0.0,
        "1c1115",
        1.0,
        "452228",
        1.8,
        "2c1b20",
        2.7,
        "1e1418",
        3.3,
        "1b1416",
        3.86,
        "453739",
        4.26,
        "97877b",
        4.75,
        "cdbca6",
        6.0,
        "c8b69c",
    )
    coat = a.grad(
        T, 0.0, "21151a", 1.0, "341f21", 2.8, "4c3c35", 3.6, "ac9980", 4.45, "d4c2a8", 6, "b9a387"
    )
    c = a.mix(tone, coat, a.smooth(58, 70, u)[:, None])
    c = a.mix(c, a.rgb("211a1d"), a.smooth(34, 27, u)[:, None] * 0.93)
    c = a.mix(c, a.rgb("715b4d"), a.smooth(36, 29, u)[:, None] * a.smooth(4.7, 6.0, T) * 0.74)
    m = a.shell(p, c)
    # Split by material on intact edges, sharing the exact positions and normals.
    ring = np.repeat(np.abs(((t - 0.5 * 12 / n) + 6) % 12 - 6), 2)
    tags = np.tile(ring, len(u) - 1)
    row = np.repeat(0.5 * (u[:-1] + u[1:]), 2 * n)
    tags = np.r_[tags, np.repeat(2.5, n * 2)]
    row = np.r_[row, np.tile([27.0, 90.0], n)]
    outer = (tags > 4.0) | ((tags > 3.0) & (row > 65.0))
    gum = tags < 2.0
    return m[outer], m[(~gum) & (~outer)], m[gum]


def tongue(game):
    # Slightly lifted tip, broad tongue body with a shallow median sulcus.
    keys = np.array(
        [
            (36.4, 3.0, 111.9, 0.42),
            (37.0, 8.2, 111.75, 1.02),
            (39.5, 14.3, 111.14, 2.1),
            (44.0, 18.8, 111.1, 3.13),
            (51.0, 22.4, 111.0, 3.45),
            (59.0, 25.1, 109.8, 3.85),
            (67.0, 27.6, 107.7, 4.25),
            (74.0, 23.1, 105.1, 4.9),
            (79.0, 11.0, 104.3, 3.7),
            (80.0, 3.0, 104.3, 1.8),
        ]
    )
    curve = PchipInterpolator(np.arange(len(keys)), keys)
    u, w, v, d = curve(np.linspace(0, len(keys) - 1, 12 if game else 34)).T
    x, y = a.ring(16 if game else 36).T
    xx = w[:, None] * x
    vv = v[:, None] - d[:, None] * y
    cleft = np.exp(-((xx / 2.8) ** 2)) * a.smooth(0.45, 1, y) * a.smooth(36, 43, u)[:, None]
    vv += 0.55 * cleft + 0.39 - 0.51 * y
    c = a.grad(u, 36, "b26c69", 41, "b9746f", 52, "884342", 67, "532829", 79, "2b171b")
    c = c[:, None, :] * (0.84 + 0.14 * y - 0.20 * cleft)[:, :, None]
    return a.shell(dog.at(u[:, None], vv, xx), c)


def tooth(game, u, v, x, height, rx, rz, bend, shade):
    # Elliptic root flowing into a blunt backward-curved crown.
    n = (7 if game else 13) if rx > 4.0 else (5 if game else 9)
    section = np.array(
        [(0.0, 0.87), (0.21, 1.0), (0.47, 0.80), (0.76, 0.52), (0.934, 0.29), (1.0, 0.135)]
    )
    t, r = PchipInterpolator(np.arange(len(section)), section)(
        np.linspace(0, len(section) - 1, (5 if rx > 4.0 else 4) if game else 10)
    ).T
    if height < 0:
        t = t[::-1]
        r = r[::-1]
    z = u + bend * t * t
    xx = x + 0.57 * np.sin(t * 2.6)
    colors = a.grad(t, 0.0, "895946", 0.28, "bc9b74", 0.53, "e0c89f", 1.0, "f2e3c3") * shade
    return a.loft(
        [(*q, rx * b, rz * b, c) for q, b, c in zip(dog.at(z, v - height * t, xx), r, colors)],
        n,
        "y",
    )


def teeth(game, upper):
    if upper:
        fang = tooth(game, 40.0, 108.0, 26.0, -9.1, 5.0, 6.7, 1.73, 0.82)
        inc = [
            tooth(game, 30.2 + 0.31 * k, 110.6, k, -4.1, 2.7, 3.5, 0.43, 0.72)
            for k in [3.0, 9.0, 15.0]
        ]
    else:
        fang = tooth(game, 35.0, 116.5, 22.0, 9.0, 5.25, 6.2, 0.46, 1.0)
        inc = [
            tooth(game, 31.1 + 0.057 * k, 116.2, k, 4.45, 2.48, 3.05, -0.69, 0.91)
            for k in [2.68, 8.1, 13.5]
        ]
    return a.pair(a.join([fang, *inc]))


def parts(game):
    chin, lip, floor = lower(game)
    yield "mandible", "coat", chin
    yield "lowerLip", "skin", lip
    yield "oralFloor", "gum", floor
    yield "tongue", "tongue", tongue(game)
    yield "lowerTeeth", "tooth", teeth(game, False)
    yield "upperTeeth", "tooth", teeth(game, True)


def weights(name, p):
    if name == "lowerTeeth":
        return {"jaw": 1.0}
    x, u, v = dog.uv(p)
    if name == "tongue":
        w = 0.983 - 0.66 * a.smooth(58.0, 80.0, u)
    else:
        # Hinge the lower jaw, but tether the cheek pouch to its upper origin.
        w = 1.0 - 0.78 * a.smooth(53.0, 66.0, u) * a.smooth(113.0, 102.0, v)
        w *= 1.0 - 0.55 * a.smooth(75.0, 90.0, u)
    return {"jaw": w, "head": 1.0 - w}
