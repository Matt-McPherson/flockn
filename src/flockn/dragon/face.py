"""Emberling — articulated dragon portrait, mm +Y up, -Z forward.

Each output corner records position, smooth outward normal and sRGB albedo.
The eye caps and orbit rims use a common parametric boundary. Jaw, ivory,
skin, lens and soft ear membranes remain identifiable after assembly.
"""

from math import cos, pi, sin

import numpy as np

from flockn.anatomy import bridge, join, mirror, mix, pair, rgb, smooth, surface, tube, unit
from flockn.anatomy import ring as circle

SEED = 1739
X, Y, Z = np.eye(3)
HEAD = np.array([0.0, 311.0, -221.0])
JAW = np.array([0.0, 306.0, -254.0])
OPTIC = unit([0.70, 0.12, -0.76])
U = unit(np.cross(Y, OPTIC))
V = np.cross(OPTIC, U)
SOCKET = np.array([54.0, 339.0, -300.0])
EYES = {k: SOCKET * np.array([sgn, 1, 1]) for k, sgn in [("R", 1), ("L", -1)]}
MATERIALS = {
    "head_": ("skin", 0.74),
    "jaw_": ("chin", 0.68),
    "eye_": ("cornea", 0.18),
    "horn_": ("ivory", 0.44),
    "jaw_fangs": ("ivory", 0.44),
    "head_fin": ("web", 0.65),
}


def skin(v, f, c):
    """Repair global orientation for mirrored stations, not individual faces."""
    pts = np.array(v)
    f = np.array(f)
    a, b, d = pts[f].transpose(1, 0, 2)
    if np.sum(np.cross(b - a, d - a) * a) < 0:
        f = f[:, ::-1]
    return surface(pts, f, np.clip(c, 0, 1))


def sweeps(rows, colors):
    rows = np.asarray(rows)
    m, n, _ = rows.shape
    v = np.vstack((rows.reshape(-1, 3), rows[0].mean(axis=0), rows[-1].mean(axis=0)))
    c = np.broadcast_to(np.asarray(colors), rows.shape)
    c = np.vstack((c.reshape(-1, 3), c[0].mean(axis=0), c[-1].mean(axis=0)))
    f = []
    for k in range(m - 1):
        f.extend(bridge(k * n, (k + 1) * n, n))
    for j in range(n):
        i = (j + 1) % n
        f.extend([(m * n, i, j), (m * n + 1, (m - 1) * n + j, (m - 1) * n + i)])
    return skin(v, f, c)


# z, cheek half breadth, crown, seam height, bottom of rounded jaw.
PROFILE = np.array(
    [
        (-388, 11, 324, 301, 298),
        (-385, 24, 333, 301, 292),
        (-379, 36, 338, 300, 287),
        (-369, 44, 339, 299, 284),
        (-355, 49, 338, 297, 279),
        (-343, 51, 339, 296, 277),
        (-331, 54, 345, 296, 276),
        (-321, 57, 355, 297, 275),
        (-310, 60, 365, 299, 274),
        (-298, 65, 373, 303, 272),
        (-286, 70, 378, 307, 270),
        (-277, 74, 380, 308, 269),
        (-266, 77, 381, 305, 268),
        (-250, 78, 380, 301, 267),
        (-232, 74, 376, 301, 268),
        (-214, 64, 367, 303, 273),
        (-199, 46, 352, 306, 281),
        (-188, 27, 336, 309, 293),
        (-183, 10, 321, 311, 305),
    ]
)


def skull():
    # One crease around the muzzle. Recesses below the orbit are sculpted
    # into the face, rather than allowing skin to show through the cornea.
    high = []
    low = []
    hues = []
    chin = []
    for z, r, top, mouth, bottom in PROFILE:
        u = np.linspace(0, pi, 15)
        a = np.cos(u)
        b = np.maximum(0, np.sin(u)) ** 0.84
        cheek = smooth(-298, -250, z)
        x = r * a * (0.952 + 0.19 * b)
        y = mouth + b * (top - mouth)
        p = np.column_stack((x, y, np.full_like(x, z)))
        rel = p * [1, 1, 1]
        rel[:, 0] = abs(x)
        rel -= SOCKET
        w = np.sqrt((rel @ U / 33) ** 2 + ((rel @ V - 2.0) / 25.0) ** 2)
        p -= np.outer(12.0 * smooth(1.27, 0.78, w), OPTIC) * np.column_stack(
            (np.sign(x), np.ones((len(x), 2)))
        )
        # A bowed roof rounds the lip and closes the upper mouth.
        p[0, 1] += 1.75 * (1.0 - cheek)
        p[-1, 1] = p[0, 1]
        arch = 0.08 + 0.32 * smooth(-197, -265, z) * smooth(-388, -372, z)
        p = np.vstack(
            (
                p,
                [-r * 0.915, mouth - 0.55, z],
                [-r * 0.67, mouth + 0.8 * arch, z],
                [0, mouth + 1.6 * arch, z],
                [r * 0.67, mouth + 0.8 * arch, z],
                [r * 0.915, mouth - 0.55, z],
            )
        )
        tint = mix(rgb("16484d"), rgb("33726b"), b)
        tint *= 1.0 - 0.15 * cheek
        tint = mix(tint, rgb("547f73"), smooth(-332, -384, z) * (0.22 + 0.51 * b))
        tint *= 1 - 0.20 * smooth(1.27, 0.70, w)[:, None]
        inner = mix(rgb("391922"), rgb("245455"), cheek)
        high.append(p)
        hues.append(np.vstack((tint, [mix(rgb("214645"), inner, smooth(-390, -373, z))] * 5)))
        # Thicker at the angle of the jaw, softly flattened at the tip.
        u = np.linspace(0, pi, 11)
        a = np.cos(u)
        b = np.maximum(0, np.sin(u)) ** 0.72
        lz = z + smooth(-364, -388, z) * 0.6
        x = r * a * (0.926 + 0.033 * cheek + 0.075 * b)
        y = mouth - 0.52 - b * (mouth - bottom)
        q = np.column_stack((x, y, np.full_like(x, lz)))
        q = np.vstack(
            (
                q,
                [-r * 0.876, mouth + 0.3, lz],
                [-r * 0.64, mouth + 0.2, lz],
                [0, mouth - 0.1, lz],
                [r * 0.64, mouth + 0.2, lz],
                [r * 0.876, mouth + 0.3, lz],
            )
        )
        shade = smooth(-311, -234, z) * (1.0 - b**2.2)
        ink = mix(rgb("eaca93"), rgb("265558"), shade)
        ink *= 0.91 + 0.09 * b[:, None]
        low.append(q)
        chin.append(np.vstack((ink, [inner] * 5)))
    top = sweeps(high, hues)
    bottom = sweeps(low, chin)
    for part, color in [(top, "397270"), (bottom, "e2bd84")]:
        # End caps at the lip seam: keep the palate from tinting the skin.
        nose = part[:, :, 2] == part[:, :, 2].min()
        part[nose, 6:9] = rgb(color)
    return top, bottom


def optical():
    # U points toward the bill, V up. The sclera, radial gold and jet pupil are
    # stations on one convex surface. Glints should come from the renderer.
    n = 24
    u, v = circle(n).T
    aperture = np.column_stack(
        (25.5 * u, -2.8 * u + np.where(v >= 0, 18.7 * v, -12.95 * (-v).clip(0) ** 0.78))
    )
    uv0 = np.array([6.7, 1.35])
    eye = []
    pigment = []
    for outline, base, gold in [
        (uv0 + np.c_[u * 2.5, v * 3.3], "2e160e", "391a11"),
        (uv0 + np.c_[u * 6.7, v * 9.55], "1b0c08", "351708"),
        (uv0 + np.c_[u * 7.2, v * 9.97], "652504", "ffa215"),
        (uv0 + np.c_[u * 11.7, v * 13.65], "a14006", "ffce37"),
        (uv0 + np.c_[u * 12.9, v * 14.05], "832c03", "f29409"),
        (uv0 + np.c_[u * 13.15, v * 14.30], "532405", "a94700"),
        (uv0 + np.c_[u * 13.37, v * 14.49], "edb665", "ffdfa0"),
        (aperture, "dda758", "ffe5b4"),
        (aperture * 1.09, "b47437", "eeba72"),
    ]:
        # Clamp iris to within the lower and upper edge of the aperture by
        # mapping each circular radius to a common boundary parameter.
        if len(eye) < 7:
            uv = outline.copy()
            # trim below the inner lower canthus
            t = uv[:, 0] / 25.5
            lo = -2.8 * t - 12.95 * (1.0 - t * t).clip(0) ** 0.39
            hi = -2.8 * t + 18.7 * np.sqrt((1.0 - t * t).clip(0))
            uv[:, 1] = np.clip(
                uv[:, 1], lo + 0.75 + (6 - len(eye)) * 0.19, hi - 1.45 - (6 - len(eye)) * 0.19
            )
        else:
            uv = outline
        x, y = uv.T
        depth = np.sqrt(40**2 - x * x - y * y) - 31.1
        eye.append(SOCKET + np.outer(x, U) + np.outer(y, V) + np.outer(depth, OPTIC))
        pigment.append(mix(rgb(base), rgb(gold), smooth(14, -9, y)))
    # Fine anatomical border, broader teal orbital ridge, then temple.
    rows = []
    colors = []
    t = np.maximum(0.0, v)
    for scale, d, c0, c1 in [
        (1.0, -4.2, "432d1e", "291b19"),
        (0.965, 0.04, "432917", "231517"),
        (1.015, 0.99, "614425", "20120f"),
        (1.10, 0.8, "33716e", "18100d"),
        (1.12, 0.32, "32716e", "123739"),
        (1.30, -0.6, "347672", "195453"),
        (1.54, -7.3, "285d5e", "32696a"),
        (1.68, -20.0, "1b5050", "184444"),
    ]:
        x = aperture[:, 0] * scale
        y = aperture[:, 1] * scale + (scale - 1) * 3.0 * t
        depth = np.sqrt(40**2 - (aperture**2).sum(1)) - 31.1 + d
        if scale > 1.2:
            depth -= 4 * smooth(0, 1.0, -u)
        rows.append(SOCKET + np.outer(x, U) + np.outer(y, V) + np.outer(depth, OPTIC))
        colors.append(mix(rgb(c0), rgb(c1), smooth(-0.25, 0.32, v)))
    # Sleeve to seat the eye behind the rim on the socket floor.
    eye.append(
        SOCKET
        + np.outer(0.88 * aperture[:, 0], U)
        + np.outer(0.88 * aperture[:, 1], V)
        - 13 * OPTIC
    )
    pigment.append([rgb("7c3812")] * n)
    # Seal the orbital collar at its back, avoiding any cap across the eye.
    f = []
    R = len(rows)
    for j in range(R):
        f.extend(bridge(j * n, ((j + 1) % R) * n, n))
    orbit = skin(np.vstack(rows), f, np.vstack(colors))
    lens = sweeps(eye, pigment)
    cap = lens[: (len(eye) - 2) * n * 2]
    cap[:, :, 3:6] = unit(cap[:, :, :3] - (SOCKET - 31.1 * OPTIC))
    lens[-2 * n :: 2, :, 3:6] = unit(lens[-2 * n :: 2, :, :3] - (SOCKET - 31.1 * OPTIC))
    return lens, orbit


def horn():
    # Fine keratin rings drop into warm honey-coloured recesses. A gentler
    # curve sweeps the last third of the horn upward to its distinct point.
    rows = [
        ([50, 356, -237], 22, 23, "204b4c"),
        ([53, 362, -226], 24, 24, "346960"),
        ([55, 363, -220], 22, 23, "91633a"),
        ([56, 364, -217], 21, 22, "d39a62"),
        ([61, 371, -201], 19, 20, "ffda9f"),
        ([62, 372, -199], 18, 19, "b37d49"),
        ([63, 373, -197], 19, 20, "ebba84"),
        ([67, 379, -181], 17, 18, "ffdfa9"),
        ([68, 380, -179], 16, 16, "b98852"),
        ([69, 380, -177], 17, 17, "f2bd83"),
        ([74, 384, -158], 15.5, 15.5, "ffdfa3"),
        ([75, 384, -156], 14, 14, "ba8447"),
        ([76, 384, -154], 15, 15, "f4c38a"),
        ([81, 383, -137], 13, 13, "ffdc9d"),
        ([82, 383, -135], 12, 12, "c39056"),
        ([83, 382, -133], 12.5, 12.5, "efd39c"),
        ([90, 379, -117], 10, 10, "e9b37a"),
        ([97, 380, -103], 8, 8, "f8c884"),
        ([104, 387, -93], 5, 5, "ffdda9"),
        ([109, 397, -87], 2.4, 2.4, "ffebc1"),
        ([111, 403, -85], 0.66, 0.66, "ffe9bc"),
    ]
    # Slow, continuous transport through the short intervals between rings.
    path = np.array([p for p, r, s, c in rows], float)
    path[:, 0] = 50 + 0.82 * (path[:, 0] - 50)
    path[:, 2] = -237 + 0.91 * (path[:, 2] + 237)
    angles = np.deg2rad(
        [22, 22, 23, 23, 22, 22, 22, 18, 17, 17, 5, 4, 3, -9, -9, -9, -7, 19, 44, 60, 68]
    )
    circ = circle(10)
    rings = []
    pig = []
    for (o, r, s, col), a, p in zip(rows, angles, path):
        axis = unit([0.302, sin(a), cos(a)])
        v = unit(np.cross(axis, X))
        u = np.cross(v, axis)
        rings.append(p + np.outer(circ[:, 0], u) * r + np.outer(circ[:, 1], v) * s)
        pig.append((1.0 + 0.095 * circ[:, 1, None]) * rgb(col))
    return sweeps(rings, pig)


def winglet():
    # Four cartilaginous fingers shape a curved, scalloped fin.
    o = np.array([63.0, 314.0, -231.0])
    normal = unit([0.8, -0.06, -0.6])
    tips = np.array(
        [
            [147.0, 342.0, -147.0],
            [133.0, 320.0, -159.0],
            [119.0, 301.0, -171.0],
            [100.0, 281.0, -186.0],
        ]
    )
    ctrl = np.array([[24, 10, -3], [16, 9, -5], [12, 7, -7], [6, 5, -7]])

    def ray(x, t):
        i = min(2, int(x))
        f = x - i
        end = mix(tips[i], tips[i + 1], f) - [
            9 * sin(f * pi) ** 0.74,
            1.3 * sin(f * pi),
            9 * sin(f * pi) ** 0.74,
        ]
        base = o + [0, (1.5 - x) * 9, 0]
        return (
            mix(base, end, t)
            + 4 * t * (1.0 - t) * mix(ctrl[i], ctrl[i + 1], f)
            + normal * (0.4 - 3.4 * t) * sin(pi * f)
        )

    deck = []
    hues = []
    for t, root, gold in [
        (0, "5d2519", "5d2519"),
        (0.26, "b4401e", "e96d24"),
        (0.59, "dc5a1d", "ff9d34"),
        (0.88, "ef6b21", "ffb54b"),
        (1.0, "ef842d", "ffa92f"),
    ]:
        rim = []
        hue = []
        for x in np.linspace(0.0, 3.0, 13):
            rim.append(ray(x, t))
            hue.append(mix(rgb(root), rgb(gold), abs(sin(pi * x))))
        deck.append(
            np.concatenate([np.array(rim) + normal * 1.15, np.array(rim[::-1]) - normal * 1.15])
        )
        hues.append(hue + hue[::-1])
    # Seal with a ruled strip instead of a centre fan: the rim is scalloped.
    f = []
    N = 26
    for a in range(len(deck) - 1):
        f.extend(bridge(a * N, (a + 1) * N, N))
    for a in range(12):
        l, h = a, 25 - a
        for tri in [(l, h, h - 1), (l, h - 1, l + 1)]:
            f.extend((tri, tuple(v + 4 * N for v in tri[::-1])))
    sail = skin(np.vstack(deck), f, np.vstack(hues))
    # Thinnest sail edge is a deliberate crease, not averaged across both sides.
    a, b, c = sail[:, :, :3].transpose(1, 0, 2)
    normals = unit(np.cross(b - a, c - a))
    sharp = (normals[:, None, :] * sail[:, :, 3:6]).sum(-1).min(-1) < 0.1
    sail[sharp, :, 3:6] = normals[sharp, None, :]
    sprigs = []
    for i in range(4):
        seq = []
        for t, k in [(0.0, 1.0), (0.23, 0.86), (0.55, 0.56), (0.83, 0.28), (1.0, 0.07)]:
            col = (
                ("225357" if t < 0.3 else "39716b")
                if i == 0
                else ("742e15" if t < 0.4 else "b14a1a")
            )
            width = 8.6 * k if i == 0 else (5.5 if i == 3 else 3.2) * k
            seq.append((ray(i, t), width, 0.9 * width, col))
        sprigs.append(tube(seq, Y, 6))
    return sail, join(sprigs)


def crest():
    # Convex overlapping scales with a raised center ridge.
    return pair(
        join(
            [
                tube(rows, X, 6)
                for rows in [
                    [
                        ([25, 352, -266], 10, 8, "9a3c19"),
                        ([28, 377, -251], 8, 12, "c85416"),
                        ([30, 387, -243], 6, 8, "ff8619"),
                        ([33, 393, -233], 3, 4, "ff9d21"),
                        ([36, 396, -222], 0.6, 0.7, "ffbc36"),
                    ],
                    [
                        ([50, 330, -218], 9, 11, "b44513"),
                        ([56, 350, -197], 10, 10, "e15212"),
                        ([56, 355, -182], 7, 7, "f1701b"),
                        ([56, 354, -166], 0.7, 0.6, "ff9b26"),
                    ],
                ]
            ]
        )
    )


def lobes(top):
    # Tap the surface of the actual upper jaw: no floating freckles or scales
    # when the loft is refined or sampled at different cross-section counts.
    a, b, c = top[:, :, :3].transpose(1, 0, 2)
    e = b - a
    f = c - a

    def cast(origin, axis):
        axis = unit(axis)
        orig = np.array(origin) + axis * 110
        h = np.cross(-axis, f)
        det = (e * h).sum(1)
        ok = det > 1.0e-6
        inv = 1 / np.where(ok, det, 1.0)
        s = orig - a
        u = (s * h).sum(1) * inv
        q = np.cross(s, e)
        v = (q @ (-axis)) * inv
        t = (f * q).sum(1) * inv
        keep = ok & (u >= -1.0e-8) & (v >= -1.0e-8) & (u + v <= 1.0 + 1.0e-8) & (t > 0)
        assert np.any(keep), (origin, axis)
        k = np.argmin(np.where(keep, t, np.inf))
        p = orig - axis * t[k]
        ns = unit((top[k, :, 3:6] * np.array([1 - u[k] - v[k], u[k], v[k]])[:, None]).sum(0))
        return p, ns

    return cast


def shield(o, axis, direction, length, width, depth, base, mid, tip, n=7):
    # Pear-shaped bony plate buried by a little less than half its depth.
    d = unit(direction)
    u = unit(np.cross(axis, d))
    v = np.cross(d, u)
    row = circle(n)
    rings = []
    paint = []
    for k, w, h, c in [
        (-0.92, 0.28, 0.05, base),
        (-0.13, 0.96, 0.24, mid),
        (0.47, 0.92, 0.36, mid),
        (0.95, 0.40, 0.32, tip),
    ]:
        rings.append(
            o
            + k * d * length
            + h * v * depth
            + np.outer(row[:, 0], u) * w * width
            + np.outer(row[:, 1], v) * w * depth
        )
        paint.append((0.82 + 0.19 * row[:, 1, None]) * rgb(c))
    return sweeps(rings, paint)


def cheek(cast):
    bits = []
    for y, z, dy, l, w, c in [
        (317, -228, -0.7, 19, 9, "327570"),
        (302, -249, -0.80, 16, 11, "286260"),
        (312, -242, -0.64, 16, 11, "3f8274"),
        (307, -262, -1.6, 14, 10, "418775"),
        (318, -259, -0.51, 13, 8.5, "519985"),
        (325, -246, -0.3, 15, 7.2, "35786e"),
    ]:
        p, n = cast([68, y, z], X)
        d = np.array([0.0, dy, 1])
        d = unit(d - n * (d @ n))
        bits.append(shield(p + n * 1.25, n, d, l, w, 3.9, "1c5053", c, "67a283", 7))
    return join(bits)


def freckles(cast):
    out = []
    for y, z, r in [
        (334, -334, 1.25),
        (330, -337, 0.96),
        (326, -329, 1.75),
        (323, -324, 1.1),
        (321, -319, 2.15),
        (319, -313, 1.15),
        (318, -307, 1.3),
        (317, -303, 1.0),
        (317, -295, 1.45),
        (318, -287, 1.63),
        (319, -279, 1.46),
        (321, -273, 1.0),
    ]:
        p, n = cast([62, y, z], X)
        side = unit(np.cross(Y, n))
        up = np.cross(n, side)
        o = p + n * 0.28
        pts = [o - 0.95 * n, o + 0.34 * n]
        pts.extend(
            o + np.outer(circle(6)[:, 0], side) * 1.58 * r + np.outer(circle(6)[:, 1], up) * r
        )
        f = []
        for j in range(6):
            f.extend([(0, 2 + (j + 1) % 6, 2 + j), (1, 2 + j, 2 + (j + 1) % 6)])
        t = skin(pts, f, rgb("ffc75a"))
        t[1::2, :, 3:6] = n
        t[::2, :, 3:6] = -n
        out.append(t)
    return join(out)


def nostrils(cast):
    o, n = cast([29.0, 323.0, -377.0], [0.76, 0.45, -0.67])
    n = unit(n + 0.12 * Y - 0.29 * Z)
    u = unit(np.cross(n, Y) + 0.81 * Y)
    u = unit(u - (u @ n) * n)
    v = unit(np.cross(n, u))
    rim = circle(12)
    deck = []
    inks = []
    for w, h, z, c in [
        (1.37, 1.42, -4.0, "306363"),
        (1.15, 1.2, 0.69, "417773"),
        (0.81, 0.77, 2.05, "497b76"),
        (0.68, 0.62, 1.96, "182f35"),
        (0.53, 0.49, 1.43, "0d1c20"),
        (0.19, 0.18, 1.17, "091619"),
    ]:
        arc = rim[:, 0]
        curve = 0.75 - 0.72 * w * arc**2
        deck.append(
            o
            + np.outer(arc, u) * 11 * w
            + np.outer((1 + 0.26 * arc) * rim[:, 1] * 5.3 * h + curve, v)
            + n * z
        )
        inks.append([rgb(c)] * 12)
    return sweeps(deck, inks)


def eyebrows():
    # Distinctive swept triangular shadow and aqua leading edge.
    rows = []
    pig = []
    for x, low, top, z, d in [
        (16, 352, 356, -315, 7.0),
        (25, 359, 367, -314, 8.0),
        (37, 364, 376, -310, 11.0),
        (49, 367, 381, -295, 14.0),
        (61, 359, 373, -278, 13.0),
        (68, 344, 353, -265, 10.0),
        (68, 330, 336, -256, 5.0),
    ]:
        h = top - low
        contour = [
            [-0.62, 0],
            [-0.99, 0.22],
            [-1.0, 0.55],
            [-0.67, 0.84],
            [0, 1.0],
            [0.82, 0.63],
            [0.91, -0.45],
            [-0.22, -0.16],
        ]
        rows.append(
            [[x + max(0, x - 23) * 0.098 * (-j), low + k * h, z + j * d] for j, k in contour]
        )
        pig.append(
            list(
                map(
                    rgb,
                    [
                        "142732",
                        "133138",
                        "194041",
                        "528975",
                        "8ac481",
                        "2a695a",
                        "17504f",
                        "1a4043",
                    ],
                )
            )
        )
    return sweeps(rows, pig)


def forehead():
    mid = shield(
        np.array([0.0, 367.0, -298]),
        unit([0, 1, -1]),
        unit([0, 0.73, 1.0]),
        30,
        15,
        6,
        "286956",
        "539e71",
        "89c37d",
        7,
    )
    sides = shield(
        np.array([17.0, 374.0, -280]),
        unit([0.25, 1, -0.62]),
        unit([0.47, 0.41, 1.0]),
        36,
        15,
        7.0,
        "3b8a66",
        "58a371",
        "97c781",
        7,
    )
    return join([mid, pair(sides)])


def fang():
    return tube(
        [
            ([46, 293, -347], 3.4, 3.0, "b89064"),
            ([49, 295, -346], 4.1, 3.7, "e2bb80"),
            ([51.0, 299.0, -344.5], 3.0, 2.75, "ffdfa9"),
            ([51.8, 302.5, -342.2], 0.8, 0.65, "ffeec8"),
        ],
        Z,
        7,
    )


def tongue():
    return tube(
        [
            ([0, 294.0, -371], 10, 2, "9c4948"),
            ([0, 295.0, -366], 24, 3.0, "c37068"),
            ([0, 295.0, -348], 33, 3.5, "c2676a"),
            ([0, 295.0, -324], 35, 4.0, "ab5053"),
            ([0, 297.0, -292], 31, 6.0, "7f303e"),
            ([0, 297.0, -271], 23, 6.0, "662634"),
        ],
        X,
        10,
    )


def build():
    upper, chin = skull()
    right, orbit = optical()
    sails, spines = winglet()
    cast = lobes(upper)
    out = {
        "head_skull": upper,
        "jaw_chin": chin,
        "eye_R_cap": right,
        "eye_L_cap": mirror(right),
        "head_socket": pair(orbit),
        "horn_ridged": pair(horn()),
        "head_fin": pair(sails),
        "head_ear": pair(spines),
        "head_crest": crest(),
        "head_plates": pair(cheek(cast)),
        "head_freckles": pair(freckles(lobes(join((upper, orbit))))),
        "head_nose": pair(nostrils(cast)),
        "head_brow": pair(eyebrows()),
        "head_crown": forehead(),
        "jaw_fangs": pair(fang()),
        "jaw_tongue": tongue(),
    }
    return out
