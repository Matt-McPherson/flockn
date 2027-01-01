"""Tideglass portrait. A continuous loft from the midline to each canthus.

All landmarks and texture fields are in anatomical millimetres. +X right,
-Y ventral. The 'head' joint is provided by the parent rig.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import BSpline, CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from flockn.anatomy import bridge, grad, mirror, mix, rgb, ring, smooth, surface, unit

TAU = np.pi * 2
CENTER = np.array([49.0, 9.0, -45.0])
RADIUS = 24.4
LOOK = unit([0.72, 0.12, -0.68])
# Positive local U sweeps toward the mantle; the outer canthus is raised.
H = unit(np.cross(LOOK, [0, 1, 0]))
V = np.cross(H, LOOK)
U = unit(0.992 * H + 0.128 * V)
V = np.cross(U, LOOK)

# Each row is an anatomical guide loop, starting at the back and going up,
# over the crown, down the arm fan and around the throat. A cubic mirror
# at the first loop keeps the meridian smooth, including under the chin.
GUIDES = np.array(
    [
        [
            [0, 10, 13],
            [0, 37, 8],
            [0, 49, -8],
            [0, 46, -35],
            [0, 34, -62],
            [0, 19, -85],
            [0, -5, -102],
            [0, -30, -99],
            [0, -42, -77],
            [0, -46, -51],
            [0, -46, -18],
            [0, -34, 9],
        ],
        [
            [26, 10, 13],
            [25, 36, 8],
            [22, 47, -8],
            [20, 45, -35],
            [18, 34, -59],
            [16, 20, -83],
            [16, -4, -101],
            [20, -29, -97],
            [25, -40, -75],
            [28, -43, -50],
            [29, -42, -17],
            [29, -33, 9],
        ],
        [
            [55, 10, 8],
            [53, 31, 4],
            [49, 41, -12],
            [39, 42, -37],
            [30, 34, -60],
            [25, 19, -79],
            [26, 0, -93],
            [33, -24, -89],
            [43, -34, -70],
            [50, -37, -47],
            [54, -34, -18],
            [55, -25, 5],
        ],
        [
            [67, 11, -5],
            [65, 27, -10],
            [57, 38, -24],
            [45, 41, -44],
            [35, 33, -61],
            [29, 18, -74],
            [30, 1, -81],
            [40, -18, -80],
            [50, -27, -65],
            [59, -31, -48],
            [64, -26, -27],
            [66, -15, -10],
        ],
        [
            [67, 12, -16],
            [66, 28, -20],
            [59, 36, -32],
            [48, 39, -48],
            [37, 32, -61],
            [31, 18, -72],
            [32, 1, -77],
            [41, -14, -75],
            [51, -23, -64],
            [60, -26, -48],
            [65, -21, -32],
            [67, -7, -20],
        ],
        [
            [74, 12, -25],
            [71, 26, -29],
            [62, 36, -39],
            [50, 38, -52],
            [39, 31, -63],
            [33, 18, -72],
            [34, 1, -76],
            [42, -13, -73],
            [52, -21, -63],
            [61, -23, -49],
            [69, -17, -38],
            [74, -5, -28],
        ],
    ],
    float,
)


def pigment(p):
    x, y, z = np.moveaxis(p, -1, 0)
    # Gentle watermarks run lengthwise down the web. More granular detail
    # comes from the exporter's fine chromatophore and relief maps.
    a = np.arctan2(x, y + 12)
    whirl = np.sin(0.18 * x + 0.099 * z + np.sin(0.26 * y)) + 0.64 * np.sin(
        0.23 * z - 0.21 * y + 0.36 * x
    )
    grain = np.sin(0.78 * x - 0.48 * z) * np.cos(0.61 * y + 0.9 * z)
    base = mix(rgb("101834"), rgb("353d63"), 0.53 + 0.18 * whirl + 0.13 * grain)
    flame = np.sin(10 * a - 0.045 * z + whirl * 0.75) + 0.37 * whirl + 0.28 * grain
    copper = mix(rgb("873a22"), rgb("ea8c4b"), 0.54 + 0.21 * grain + 0.12 * whirl)
    base = mix(base, copper, smooth(0.93, 1.94, flame) * (0.88 - 0.5 * smooth(-74, -30, z)))
    alt = y + 2 + 0.1 * (z + 20) + 2 * whirl
    belly = mix(rgb("875446"), rgb("efc8a9"), smooth(-4, -40, alt) + 0.072 * whirl)
    base = mix(base, belly, smooth(-1, -27, alt))
    # Neck ruff: a pale rolled edge and its shaded recess at the mantle.
    fold = z + 16 - 3 * np.cos(a * 2)
    base *= (1 - 0.37 * np.exp(-(((fold - 3) / 3) ** 2)))[..., None]
    return mix(base, rgb("d49363"), 0.58 * np.exp(-(((fold + 2) / 2.5) ** 2)))


def face(game):
    n = 52 if game else 104
    c, s = ring(n).T
    # Guides and orbicularis are one patch. There are no intersecting
    # cheek, brow, web or collar primitives and no gaps under the hood.
    at = np.arange(n) * 12 / n
    loops = list(
        CubicSpline(np.arange(13), GUIDES[:, list(range(12)) + [0]], axis=1, bc_type="periodic")(at)
    )
    loops.insert(0, loops[1] * [-1, 1, 1])
    upper = smooth(-0.19, 0.69, s)
    dart = smooth(0.76, 1.0, -c)
    # horizontal radius, vertical radius, depth along gaze, additional
    # projection at the upper eyelid, dorsal and ventral pigments
    profile = [
        (29.7, 27, 10, 4, "273155", "6b4639"),
        (28.6, 25.9, 11, 6, "131a37", "74534a"),
        (27.8, 25.5, 11.6, 6.6, "865339", "513936"),
        (27.3, 24.9, 12.5, 6.8, "322840", "282130"),
        (26, 23.6, 13.2, 7.1, "bb6530", "564840"),
        (24.8, 22, 13.7, 7.9, "dc8b5b", "716258"),
        (23.6, 20.5, 13.3, 7.7, "92482d", "473537"),
        (22.9, 20.1, 12.9, 6.9, "44231e", "252432"),
        (22.4, 20, 11.9, 4.9, "170f18", "312838"),
        (22, 19.8, 10.9, 3.8, "211a23", "a8aaaa"),
        (19.8, 17.1, 8, 2, "0e101c", "171828"),
        (16, 14, 5, 1, "0e101c", "11131c"),
    ]
    dyes = [np.zeros((n, 3)) for _ in loops]
    for i, (w, h, d, b, top, low) in enumerate(profile):
        u = c * w - dart * (2.6 + 0.55 * upper) * smooth(10, 5, i)
        v = s * (h - 2.4 * upper * smooth(2, 7, i)) - 1.14 * dart
        depth = d + b * upper - dart * 2.7 - 0.8 * c**2
        loops.append(CENTER + np.outer(u, U) + np.outer(v, V) + np.outer(depth, LOOK))
        dyes.append(mix(rgb(low), rgb(top), smooth(-0.33, 0.21, s)))
    # Open, uniform cubic control lattice. Concentrate samples on the long
    # crown and the return of the lid rather than the buried socket floor.
    k = len(loops) - 3
    knots = np.arange(len(loops) + 4) - 3
    t = np.r_[
        np.linspace(0, 5, 19 if game else 48, endpoint=False),
        np.linspace(5, k - 0.15, 18 if game else 39),
    ]
    p = BSpline(knots, loops, 3)(t)
    p[0, :, 0] = 0
    x, y, z = np.moveaxis(p, -1, 0)
    # A high supraocular arch with its own shadow trough across the crown.
    crest = np.exp(-(((t[:, None] - 6.25) / 2.48) ** 2)) * smooth(-0.04, 0.94, s)
    y += 9.2 * crest - 4.5 * np.exp(-(((z + 45) / 26) ** 2)) * smooth(43, 10, x) * smooth(5, 41, y)
    z -= 1.65 * crest
    # Carry the web out below the medial commissure, giving the two
    # dorsolateral arm roots a sufficiently deep bed of muscle.
    cheek = np.exp(-(((y + 7) / 15) ** 2)) * smooth(-61, -74, z) * smooth(7, 4, t[:, None])
    z -= 7.2 * cheek * smooth(8, 34, x)
    x += 3.1 * cheek * smooth(6, 30, x)
    x += (
        9.3
        * np.exp(-(((y + 6) / 11) ** 2) - ((z + 78) / 10) ** 2)
        * smooth(11, 36, x)
        * smooth(66, 37, x)
    )
    a = np.arctan2(x, y + 12)
    # Fluted apron, eight lobes aligned with the arm roots; a fold at the
    # neck. All offsets taper to zero before reaching the eyelids.
    flute = -np.cos(8 * a) * smooth(-59, -84, z) * smooth(-103, -88, z)
    fold = z + 16 - 3 * np.cos(2 * a)
    bulge = (
        1.6 * flute
        + 2.35 * np.exp(-(((fold + 2) / 4.2) ** 2))
        - 1.4 * np.exp(-(((fold - 3) / 3.4) ** 2))
    ) * smooth(6, 3, t[:, None])
    p[:, :, 0] += bulge * np.sin(a)
    p[:, :, 1] += bulge * np.cos(a)
    p[0, :, 0] = 0
    color = mix(pigment(p), BSpline(knots, dyes, 3)(t), smooth(5.75, 7.3, t[:, None]))
    # Small pigment islands break up the solid crown and copper brow.
    field = (
        np.sin(0.58 * x + 0.19 * z + 0.31 * y)
        + np.cos(1.04 * y + 0.82 * z)
        + np.sin(0.36 * z + 0.92 * x - 0.84 * y)
        + 0.62 * np.sin(0.31 * x - 0.38 * z)
    )
    stain = smooth(1.9, 3.42, field) * smooth(13, 8, t[:, None]) * smooth(-17, 20, y)
    color = mix(color, rgb("df6521"), stain * 0.91)
    color *= (1 + 0.13 * np.sin(27 * a + z * 0.39) * np.sin(x * 0.89 + z * 0.83))[..., None]
    # Seal each orbital well under the spherical eye.
    m = len(p) * n
    v = np.vstack([p.reshape(-1, 3), CENTER + LOOK * 4])
    q = np.vstack([np.clip(color.reshape(-1, 3), 0, 1), rgb("11131c")])
    f = []
    for i in range(0, m - n, n):
        f.extend(bridge(i, i + n, n))
    f.extend((m, m - n + j, m - n + (j + 1) % n) for j in range(n))
    half = surface(v, np.array(f)[:, ::-1], q)
    seam = half[:, :, 0] == 0
    half[seam, 3] = 0
    half[seam, 3:6] = unit(half[seam, 3:6])
    return np.concatenate([half, mirror(half)])


def globe(game):
    # A full sphere for rotation with no clipping of the corneal horizon.
    # The front orthographic UV projection extends to the equator, then
    # remains on the charcoal sclera on the normally hidden hemisphere.
    m, n = (16, 32) if game else (30, 64)
    a = np.arange(1, m)[:, None, None] * np.pi / m
    radial = ring(n) @ np.stack([U, -V])
    ns = np.vstack([LOOK, (np.cos(a) * LOOK + np.sin(a) * radial).reshape(-1, 3), -LOOK])
    f = [(0, i + 1, (i + 1) % n + 1) for i in range(n)]
    for i in range(1, len(ns) - 1 - n, n):
        f.extend(bridge(i + n, i, n))
    f.extend((len(ns) - 1, len(ns) - 1 - n + (i + 1) % n, len(ns) - 1 - n + i) for i in range(n))
    f = np.array(f)
    uv = 0.5 + 0.49 * (ns @ np.stack([U, -V]).T)
    colors = mix(rgb("121525"), rgb("ffffff"), smooth(-0.25, -0.001, ns @ LOOK))
    return surface(CENTER + RADIUS * ns, f, colors, ns), uv[f]


def iris():
    """Paint a seeded gold, malachite and honey iris; no source images.

    The W edges are cubic curves independent of the radial fibril field.
    Distances are in mm so the pupil piping stays delicate at both LODs.
    """
    size = 1024
    rng = np.random.default_rng(71431)
    ax = ((np.arange(size, dtype="f") + 0.5) / size - 0.5) * (RADIUS / 0.49)
    x, y = np.meshgrid(ax, -ax)
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)

    def noise(sigma, axes=None):
        f = gaussian_filter(rng.standard_normal((size, size), dtype="f"), sigma, mode="wrap")
        if axes is not None:
            f = map_coordinates(f, axes, order=1, mode="grid-wrap")
        return f / f.std()

    grit = noise(0.42)
    islands = noise(6.4)
    wisp = noise(18)
    # Aqueous bundles of radial threads fan away from the W. Variegate
    # the ray angle and stop lengths so that the fibers do not form spokes.
    rays = theta + 0.025 * noise(26) + 0.009 * islands + 0.07 * np.sin(5 * theta + 0.16 * r)
    polar = (r * 31, rays * (size / TAU))
    striae = noise((33, 0.7), polar)
    bundles = noise((68, 2.8), polar)
    dots = noise(0.94)
    fleck = 0.21 * islands + 0.35 * grit + 0.39 * dots + 0.35 * striae + 0.32 * bundles
    # Arched horns and an undulating, softly pinched aperture.
    hull = np.array(
        [
            [-14.6, 5.6],
            [-13.25, 4.42],
            [-9.1, 2.02],
            [-5.9, 2.1],
            [-1.28, 4.16],
            [2.2, 4.62],
            [7.5, 1.88],
            [11, 1.54],
            [13.55, 3.66],
            [14.56, 5.54],
            [14.87, 4.82],
            [14.43, 1.72],
            [12.48, -2.96],
            [9.25, -5.86],
            [6.21, -5.91],
            [1.36, -3.26],
            [-1.5, -3.1],
            [-6.85, -5.43],
            [-10.9, -4.88],
            [-13.43, -1.96],
            [-14.97, 3.66],
            [-14.6, 5.6],
        ]
    )
    hull[:, 1] *= 0.91
    arclength = np.r_[0, np.linalg.norm(np.diff(hull, axis=0), axis=1).cumsum()]
    line = CubicSpline(arclength, hull, bc_type="periodic")(np.linspace(0, arclength[-1], 1200))
    contour = (line * [0.49, -0.49] / RADIUS + 0.5) * size
    aperture = Image.new("1", (size, size))
    ImageDraw.Draw(aperture).polygon(contour.ravel().tolist(), 1)
    mask = np.asarray(aperture)
    d = (distance_transform_edt(~mask) - distance_transform_edt(mask)) * RADIUS / (size * 0.49)
    d = gaussian_filter(d, 1.33)
    glow = smooth(9, 0.5, d + 0.65 * islands)
    value = 0.57 + 0.32 * fleck + 0.29 * glow - 0.024 * r + 0.08 * wisp
    gold = grad(
        value,
        -0.14,
        "351e13",
        0.14,
        "844219",
        0.36,
        "c87713",
        0.56,
        "f7b532",
        0.83,
        "ffe672",
        1.16,
        "fffad6",
    )
    tide = smooth(1, 16, y) * smooth(-13, -2, x) * smooth(17, 5, x)
    teal = grad(value, -0.05, "151f31", 0.25, "356260", 0.55, "85d4c0", 0.88, "ffe484")
    base = mix(gold, teal, tide * 0.89)
    limb = smooth(11.5, 20.2, r + 0.6 * islands + 0.57 * bundles)
    base = mix(base, rgb("201b20"), limb * 0.94)
    base = mix(
        base,
        rgb("fff9c5"),
        smooth(1.18, 2.5, dots + 0.55 * grit + 0.46 * striae)
        * smooth(22, 17, r)
        * smooth(-0.1, 0.6, d),
    )
    base = mix(base, rgb("23212a"), smooth(20.2, 22.8, r))
    base = mix(base, rgb("10101a"), smooth(23, 24, r))
    # Charcoal limbus, an inner blue meniscus and a luster at the lower lip.
    base = mix(base, rgb("0c0c16"), 0.65 * np.exp(-(((r - 20.75) / 0.48) ** 2)))
    sheen = np.exp(-(((r - 21.17) / 0.2) ** 2)) * smooth(0, -14, y) * (1 + 0.14 * grit)
    base = mix(base, rgb("a8c6d8"), 0.32 * sheen)
    base *= (1 - 0.38 * smooth(12, 20, y))[..., None]
    # A very narrow molten rim against the deep ink of the pupil.
    base = mix(base, rgb("ffd351"), smooth(0.68, 0.08, d))
    base = mix(base, rgb("fffdba"), smooth(0.23, 0.06, abs(d - 0.095)))
    pupil = mix(rgb("02050b"), rgb("101724"), smooth(-3.1, 0.08, d) * 0.58)
    base = mix(pupil, base, smooth(-0.05, 0.025, d))
    # Cool subsurface caustic. Specular highlights remain view dependent.
    pool = ((x + 6) / 6.5) ** 2 + ((y - 13) / 4.4) ** 2
    base = mix(base, rgb("dbefff"), 0.47 * np.exp(-pool))
    return Image.fromarray(np.rint(np.clip(base, 0, 1) * 255).astype("u1"))


def parts(game=False):
    yield "hood", "skin", face(game)
    eye, uv = globe(game)
    yield "iris_R", "eye", eye, uv
    yield "iris_L", "eye", mirror(eye), uv[:, ::-1].copy()


def bones():
    return {
        f"{role}_{side}": ("head", CENTER * [s, 1, 1])
        for side, s in [("L", -1), ("R", 1)]
        for role in ["gaze", "lid"]
    }


def weights(name, p):
    if name.startswith("iris_"):
        return {"gaze_" + name[-1]: 1.0}
    local = p * [1.0, 1.0, 1.0]
    local[:, 0] = abs(local[:, 0])
    u, v, d = np.stack([U, V, LOOK]) @ (local - CENTER).T
    w = smooth(1, 16, v) * smooth(1, 16, d) * smooth(36, 23, np.hypot(u, v))
    return {"head": 1 - w, "lid_L": w * (p[:, 0] < 0), "lid_R": w * (p[:, 0] >= 0)}


def pose(clip, u):
    t = TAU * (u % 1)
    wave = np.sin(t)
    if clip == "Hover":
        yaw = 5.6 * np.tanh(3 * wave) + 0.85 * np.sin(3 * t + 0.7)
        pitch = 3.6 * np.sin(t + 0.8) + 1.5 * np.sin(2 * t)
        focus = 2.7 * np.cos(t)
        lift = 0.6 * wave - 1.25 * max(0, np.cos(t - 0.8)) ** 16
    elif clip == "Signal":
        open_ = (0.5 - 0.5 * np.cos(t)) ** 0.7
        yaw = 3.1 * np.sin(2 * t)
        pitch = 5 * open_ - 2.4 * np.sin(2 * t)
        focus = 6.1 * open_
        lift = 2.4 * open_ - 0.4
    else:
        yaw = -3.8 * np.sin(t - 0.64)
        pitch = -2.7 * wave
        focus = 3 + 0.75 * np.sin(2 * t)
        lift = -0.9 + 0.55 * np.cos(2 * t)
    rot, delta = {}, {}
    for side, s in [("R", 1), ("L", -1)]:
        rot["gaze_" + side] = [pitch * 0.72, yaw + focus * s, s * pitch * 0.72]
        h = lift + pitch * 0.09 + 0.09 * yaw * s
        delta["lid_" + side] = [s * 0.13 * h, h, -0.14 * h]
    return rot, delta
