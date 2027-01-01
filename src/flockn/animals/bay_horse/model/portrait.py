"""Parametric skull and muzzle, measured in an oblique frame along the nasal bone."""

import numpy as np
from contract import at
from scipy.interpolate import CubicSpline

from flockn import anatomy as a
from model.form import S, bump, hill

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
T = a.unit([0, -0.835, -0.55])
D = a.unit([0, 0.55, -0.835])
P = at(125, 40)
# Distance along skull, dorsal line, mandibular line, half breadth (mm).
SKULL = np.array(
    [
        (-7, -10, -17, 30),
        (-5, -3, -25, 57),
        (0, 5, -31, 79),
        (6, 10, -37, 88),
        (18, 13.9, -51, 92),
        (30, 15.5, -65, 101),
        (39, 15.6, -72, 110),
        (47, 14.6, -75, 113),
        (58, 12.3, -75.2, 115),
        (68, 11.6, -72.6, 111),
        (78, 11.4, -65.7, 99),
        (88, 10.6, -55.6, 88),
        (97, 9, -51.6, 81),
        (106, 7.2, -49.8, 76),
        (114, 5.75, -46.7, 76),
        (120, 4.25, -44, 77),
        (125, 3.5, -43, 79),
        (131, 3, -44.5, 83),
        (137, 1.5, -46, 81),
        (141, -0.3, -45.5, 77),
        (145, -4.8, -42, 69),
        (148, -8.5, -37, 60),
        (150, -11.5, -32, 50),
        (151, -13.8, -29, 40),
        (152, -17.5, -24.8, 24),
        (152.35, -19.6, -22.2, 10),
    ]
)
curve = CubicSpline(SKULL[:, 0], SKULL[:, 1:])


def plane(t, th):
    t, th = np.broadcast_arrays(t, th)
    front, back, width = np.moveaxis(curve(t), -1, 0)
    co, si = np.cos(th), np.sin(th)
    dep = 0.5 * (front + back + (front - back) * co)
    x = si * width
    # Flatten forehead and plane under orbit; pinch temples, push masseter
    # out behind facial crest. Hint the paired mandibular rami under chin.
    dep += 2.4 * bump((t - 46) / 42) * bump((co - 0.75) / 0.26)
    dep += 3.3 * bump((t - 65) / 24) * a.smooth(-0.93, -1, co)

    def b(u, d, r, l, tilt=0):
        return hill(t, dep, u, d, r, l, tilt)

    relief = (
        11 * b(43, -13, 12, 17)
        + 14 * b(59, -49, 22, 19)
        - 9 * b(76, -26, 20, 7, 0.13)
        + 8 * b(64, -19, 18, 5, 0.05)
        - 9 * b(94, -37, 18, 6, 0.18)
        - 4 * b(91, -8, 24, 8, -0.06)
        + 5 * b(110, -19, 18, 5, 0.19)
    )
    relief += 7 * b(72, -55, 20, 11, -0.39) + 5 * b(58, -33, 13, 6, 0.49)
    relief -= 5 * b(87, -44, 13, 3.7, 0.18) + 7 * b(20, -6, 10, 8, -0.08)
    relief += 6 * b(42, -4, 12, 10, 0.33) + 4 * b(101, -30, 25, 5, 0.18)
    return _crown(t, si, dep, x, relief)


def _crown(t, side, dep, x, relief):
    """Upper sections only. Preserve the poll, throat and muzzle interface."""
    mask = a.smooth(14, 35, t) * a.smooth(94, 78, t)

    def b(u, d, r, l, tilt=0):
        return hill(t, dep, u, d, r, l, tilt)

    # Frontal table broad above the orbit, narrowing over the lacrimal bone.
    table = (
        10 * b(40, -4, 14, 15)
        + 7 * b(45, 2, 14, 11, 0.15)
        - 4 * b(28, -8, 11, 10, -0.25)
        - 5 * b(62, -2, 11, 6, -0.1)
        + 5.5 * b(30, -16, 9, 8, 0.12)
        + 4 * b(52, -14, 12, 11, 0.15)
    )
    # The zygomatic arch continues as a long facial crest, with a rounded
    # termination and hollow on the masseter side. Then the soft nose takes over.
    crest = dep + 11.5 + 1.35 * bump((t - 65) / 11) + 0.16 * (48 - t) * a.smooth(47, 27, t)
    arch = (
        8 * b(37, -13.6, 13, 4, 0.23)
        + 4.7 * b(31, -13, 10, 2.9, 0.45)
        + (6.2 * bump((t - 67) / 18) + 4 * bump((t - 52) / 8)) * bump(crest / 5.1)
    )
    tip = (
        9 * b(78, -10.5, 6.6, 4.1, 0.16)
        - 6 * b(84, -12, 3.5, 5, 0.15)
        + 3.8 * b(85, -5.8, 7, 2.3, 0.28)
        - 3.8 * b(81, -4.5, 7, 2.2, 0.28)
    )
    hollow = (
        -6.1 * b(68, -17.8, 15, 4.1, 0.18)
        - 3.25 * b(48, -18.5, 15, 4.8, 0.2)
        - 5.5 * b(83, -32, 12, 8, -0.22)
        - 3 * b(72, -4, 13, 4.4, 0.13)
    )
    # Broad rounded masseter with a turning edge where the facial vessels
    # cross onto the mandible. The depression wraps under the chin, too.
    edge = t - 82.7 + 0.019 * (dep + 33) ** 2
    cheek = (
        16 * b(56, -44, 22, 22)
        + 11 * b(70, -50, 15, 12, -0.39)
        + 6 * b(55, -28, 16, 8, 0.31)
        + 6 * b(79, -24, 15, 4.5, 0.16)
        + 4.5 * b(88, -21, 11, 4, 0.5)
        + 7 * b(69, -35, 11, 11, -0.15)
        - 5.5 * bump(edge / 4.6) * bump((dep + 36) / 17)
    )
    relief += mask * (table + arch + tip + hollow + cheek - relief)
    x += np.sign(side) * relief * a.smooth(0.14, 0.78, abs(side))
    # Soften the step at the glabella; turn under more abruptly below the eye.
    dep += mask * (
        -0.55 * b(41, 15, 15, 8)
        + 0.72 * b(59, 10, 11, 6)
        - 0.6 * b(74, 5, 16, 3)
        - 0.74 * b(74, -68, 7, 8, 0.59)
        + 2.65 * b(86, -55, 7, 9, 0.81)
    )
    return P + S * (t[..., None] * T + dep[..., None] * D) + x[..., None] * X


def axes(n):
    n = a.unit(n)
    h = a.unit(np.cross(n, Y))
    v = np.cross(h, n)
    return h, v, n


H, V, N = axes([0.88, 0.075, -0.48])
# The entire optical and lid assembly follows this seat, including its pivots.
ORBIT = P + S * (48.5 * T - 3.15 * D) + 107.8 * X
EYE = ORBIT - N * 13
APEX, DEPTH = 26.65, 40.52
LIMBUS = np.array([30.24, 24.69]) * 0.5
PUPIL = np.array([17.09, 11.73]) * 0.5
WIDTH = 18.6
UP, DOWN = 0.382, 0.387
TILT = 0.127
A, B, M = axes([0.755, -0.15, -0.64])
NOSE = plane(136.5, 0.92)
EAR = at(133, 50, 68)


def head(game):
    # Adaptive sampling around socket, nostril and lips.
    ts = [
        -7,
        -4,
        1,
        7,
        15,
        23,
        29,
        34,
        38,
        41,
        44,
        47,
        50,
        53,
        57,
        62,
        68,
        74,
        80,
        87,
        94,
        101,
        108,
        114,
        119,
        121,
        123,
        124.5,
        126,
        129,
        132,
        135,
        138,
        141,
        144,
        146,
        147,
        148,
        149,
        150,
        150.3,
        150.6,
        151,
        151.5,
        152,
        152.35,
    ]
    ang = [
        0,
        0.082,
        0.17,
        0.25,
        0.34,
        0.49,
        0.66,
        0.8,
        0.94,
        1.07,
        1.21,
        1.34,
        1.48,
        1.65,
        1.84,
        2.12,
        2.30,
        2.4,
        2.50,
        2.72,
        2.92,
        np.pi,
    ]

    def sample(vals, lo, hi):
        n = len(vals) - 1
        r = np.arange(n + 1) if game else np.linspace(0, n, n * 3 + 1)
        sections = np.interp(r, np.arange(n + 1), vals)
        mids = (sections[1:] + sections[:-1]) * 0.5
        return np.sort(np.r_[sections, mids[(mids > lo) & (mids < hi)]])

    aa = sample(ang, 1.05 if game else 0.90, 1.41 if game else 1.63)
    tt = sample(ts, 32 if game else 33, 87)
    if game:
        aa = np.sort(np.r_[aa, [(u + v) * 0.5 for u, v in zip(aa, aa[1:]) if 1.01 < u < 1.47]])
        tt = np.sort(np.r_[tt, [(u + v) * 0.5 for u, v in zip(tt, tt[1:]) if 57 <= u < 87]])
    t, th = np.meshgrid(tt, np.r_[aa, -aa[-2:0:-1]], indexing="ij")
    # Spread the fine angular samples over the crest and its turning edge.
    focus = np.interp(
        abs(th),
        [0, 0.49, 0.8, 1.07, 1.21, 1.34, 1.48, 1.65, 1.84, 2.12, 2.50, np.pi],
        [0, 0.49, 0.77, 0.95, 1.15, 1.32, 1.44, 1.54, 1.69, 1.93, 2.50, np.pi],
    )
    th += np.sign(th) * (focus - abs(th)) * a.smooth(18, 34, t) * a.smooth(94, 83, t)
    # Warp angular samples to follow the curved commissure so that a real
    # shared groove, not a line stuck on top, survives at game resolution.
    front, back, _ = np.moveaxis(curve(t), -1, 0)
    lip = -37 + 0.14 * (t - 121) + 0.0048 * (t - 127) ** 2
    target = np.arccos(np.clip((2 * lip - front - back) / (front - back), -0.945, 0.5))
    amt = a.smooth(111, 122, t) * a.smooth(152, 148, t)
    th += (
        np.sign(th)
        * (target - 2.4)
        * a.smooth(1.42, 2.4, abs(th))
        * a.smooth(np.pi, 2.4, abs(th))
        * amt
    )
    p = plane(t, th)
    s = np.where(th < 0, -1, 1)
    q = p.copy()
    q[..., 0] *= s
    h, v, n = (q - ORBIT) @ H, (q - ORBIT) @ V, (q - ORBIT) @ N
    # Broad pigment under the orbit. Sculpt the seat and fine lid transitions
    # in brow(), after the unbroken surface has been sampled along the folds.
    r = np.hypot(h / 29, (v - 0.132 * h) / 23)
    orbit = 0.16 * a.smooth(-57, -34, n) * a.smooth(2.25, 1.20, r)
    # A single incision turns from both commissures round the incisors.
    # Displace along the lip line, even at the centre plane; carry the
    # lower return further into the round, hanging chin below it.
    u = (p - P) @ D / S
    gap = u - lip
    x = q[..., 0].copy()
    w = a.smooth(120, 124, t)
    turn = 53 * a.smooth(136, 151, t)
    radius = np.sqrt(x * x + turn * turn + 9)
    pad = bump((gap - 3.25) / 3.4)
    jaw = bump((gap + 3.0) / 3.6)
    pinch = bump(gap / 1.28)
    dimple = hill(t, gap, 123, 0, 1.6, 2.6)
    depth = (4.8 * pad + 7.6 * jaw - 10.8 * pinch) * w - 4 * dimple * a.smooth(115, 121, t)
    # Slim the lip below the flared alae and gently round its two lobes.
    narrow = hill(t, u, 143, -28, 11, 15, 0.18) * a.smooth(105, 123, t)
    q[..., 0] += x * (depth / radius - 0.118 * narrow)
    cleft = bump(x / 8) * a.smooth(144, 150, t) * a.smooth(-34, -23, u)
    bulb = a.smooth(144, 152, t) * bump((u + 18) / 9) * (1 + 0.58 * bump((x - 25) / 15))
    chin = hill(t, u, 147, -40, 5.3, 7.5) * w
    contact = hill(t, u, 151, -30, 5.2, 10) * a.smooth(-7, -18, u) * w
    roll = hill(t, u, 150, -34, 4.5, 6.5) * a.smooth(-7, -18, u) * w
    advance = turn * depth / radius + 2.8 * bulb - 1.8 * cleft + 8.5 * roll
    lift = (
        (0.14 + 0.0096 * (t - 127)) * advance
        - 8.5 * chin
        + 5 * a.smooth(144, 151, t)
        + 11.8 * contact
    )
    q += advance[..., None] * T + lift[..., None] * D
    # Cup the short free end of the lower lip. Dish softly between the chin
    # and rami, and relieve the skin directly above the mouth corner.
    y, z = q[..., 1] - NOSE[1], q[..., 2] - NOSE[2]
    q[..., 2] -= 6.35 * bump((y + 92) / 10) * a.smooth(76, 26, z) * w
    q[..., 1] -= 5.6 * bump((z - 63) / 28) * a.smooth(-80, -101, y) * w
    q[..., 1] += 2.2 * bump(x / 13) * bump((y + 81) / 9) * w
    corner = hill(t, gap, 124, 5.7, 3.3, 1.85, 0.66) * a.smooth(114, 120, t)
    crease = hill(t, gap, 123, 8.4, 3.7, 1.65, 0.65) * a.smooth(114, 120, t)
    furrow = hill(t, gap, 134, 11, 5, 2.65, 0.66) * w
    q[..., 0] += (3.2 * corner - 2.5 * crease - 1.85 * furrow) * a.smooth(5, 55, x)
    q[..., 0] *= s
    # Bay coat, lighter planes on bridge; charcoal leather and pale snip.
    c = a.grad(
        t,
        -6,
        "592c1b",
        31,
        "733416",
        60,
        "82401f",
        98,
        "99512a",
        115,
        "985534",
        123,
        "966649",
        131,
        "644637",
        138,
        "44332d",
        151,
        "322b28",
    )
    c *= (
        1
        + 0.10 * bump((u + 6) / 17)
        - 0.20 * a.smooth(-28, -65, u)
        + 0.06 * np.sin(t * 0.1 + th * 3)
    )[:, :, None]
    c = a.mix(c, a.rgb("261a17"), orbit * a.smooth(1.88, 1.20, r))
    c = a.mix(c, a.rgb("514741"), a.smooth(114, 134, t) * a.smooth(-3, -23, u) * 0.75)
    c = a.mix(c, a.rgb("544944"), a.smooth(114, 132, t) * a.smooth(-31, -10, u) * 0.69)
    c *= (
        1
        + 0.18 * pad * w
        + 0.18 * jaw * w
        + 0.055 * chin
        - 0.10 * cleft
        - 0.13 * bulb
        - 0.10 * dimple * a.smooth(115, 121, t)
        + 0.10 * corner
        - 0.11 * crease
        - 0.05 * furrow
    )[:, :, None]
    c = a.mix(c, a.rgb("191212"), w * bump(gap / 1.13))
    # Tear trough, facial artery and paired planes either side of nasal bone.
    c *= (
        1
        + 0.10 * bump((r - 1.62) / 0.2) * orbit
        - 0.055 * bump((r - 1.81) / 0.17) * orbit
        - 0.113 * hill(t, u, 81, -28, 16, 6, 0.14)
        + 0.084 * hill(t, u, 85, -19, 23, 6, 0.04)
        + 0.115 * hill(t, u, 104, -38, 18, 7, -0.12)
        - 0.087 * hill(t, u, 86, 6, 32, 3, -0.09)
    )[:, :, None]
    # Inset on surface rather than a texture overlay. Slightly asymmetric star.
    tri, guards = brow(nostril(game, q, c, tt, aa), game)
    # The socket rim overlaps the moving outer lid. Ease the seam normals
    # toward a continuation of the skin; leave the actual opening recessed.
    pp = tri[:, :, :3].copy()
    sign = np.sign(pp[..., 0])
    pp[..., 0] *= sign
    row = pp - ORBIT
    hh = row @ H
    vv = row @ V
    nn = row @ N
    radius = np.hypot(hh / 20.6, (vv - 0.132 * hh) / 13.2)
    w = a.smooth(-15, 6, nn) * a.smooth(1.76, 1.25, radius)
    match = a.unit(N + (0.023 * hh)[..., None] * H + (0.021 * vv)[..., None] * V)
    match[..., 0] *= sign
    tri[:, :, 3:6] = a.unit(a.mix(tri[:, :, 3:6], match, w))
    p = tri[:, :, :3] - P
    t = p @ T / S
    u = p @ D / S
    x = p[:, :, 0]
    width = np.interp(
        t,
        [18, 23, 30, 35, 40, 51, 64, 76, 94, 106, 117, 131, 137, 140, 144],
        [-1, 10, 22, 25, 14, 10, 8, 9, 12, 9, 4, 3, 6, 9, -1],
    )
    wave = np.sin(t * 0.16) * 1.8 + np.sin(t * 0.53 + 0.2) + np.sin(t * 2.47) * 0.57
    field = (
        width
        - abs(x + wave)
        + 0.84 * np.sin(t * 2.17 + x * 0.46)
        + 0.68 * np.sin(t * 3.9 - x * 0.61)
    )
    field = np.minimum(field, (u + 11) * 2)
    field = np.minimum(field, np.minimum(t - 17, 144 - t))
    field = np.where(abs(field) < 0.16, np.copysign(0.16, field), field)
    skin = a.inset(tri, field, a.mix(a.rgb("ede7dd"), a.rgb("bb9481"), a.smooth(118, 140, t)))
    return skin, a.join([whiskers(game, tt, aa, q), guards])


def brow_arch(h):
    # Cross the nasal end low, then sweep up onto the temporal plane.
    return 31.6 + 0.125 * h - 0.0051 * h * h - 1.55 * bump((h + 25) / 12)


def brow_frame(p):
    q = p[..., :3].copy()
    q[..., 0] = abs(q[..., 0])
    q -= ORBIT
    h, v, n = q @ H, q @ V, q @ N
    return h, v, n, v - brow_arch(h)


def brow_grid(tri, game, side):
    """Retessellate one orbit in the tangent frame, using existing seam edges."""
    from scipy.spatial import Delaunay

    pts, ids = np.unique(tri.reshape(-1, 9), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    h, v, n, _ = brow_frame(pts)
    uv = np.column_stack([h, v])
    replace = ((np.hypot(h / 70, (v - 8) / 68) < 1) & (n > -55))[faces].any(1)
    base = np.unique(faces[replace])
    outer = faces[~replace]

    def edges(f):
        return np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)

    perimeter, count = np.unique(edges(faces[replace]), axis=0, return_counts=True)
    rim = perimeter[count == 1]

    def inside(points, border):
        start, end = border.transpose(1, 0, 2)
        x, y = points.T[:, :, None]
        dx, dy = (end - start).T
        cross = (start[:, 1] > y) != (end[:, 1] > y)
        return np.logical_xor.reduce(
            cross & (((x - start[:, 0]) * dy - (y - start[:, 1]) * dx) * dy < 0), axis=1
        )

    # Resolve the skin under the lashes with concentric samples matching the
    # seat. Above the lid switch to open arcs along the folded brow instead.
    scale = 1 if game else 2

    def stations(sequence):
        t = np.arange(len(sequence))
        return np.interp(np.linspace(0, t[-1], t[-1] * scale + 1), t, sequence)

    x, w = np.meshgrid(
        stations([-47, -39, -32, -27, -22, -17, -12, -7, -2, 3, 8, 13, 18, 23, 29, 36, 45]),
        stations([-11.4, -9.5, -7.7, -5.8, -3.9, -2, 0, 2.5, 5, 9, 14, 20, 27]),
    )
    y = w + brow_arch(x)
    sites = [np.column_stack([x.ravel(), y.ravel()]), np.zeros((1, 2))]
    for r in stations(
        [0.52, 0.74, 0.89, 1.0, 1.1, 1.21, 1.34, 1.48, 1.61, 1.75, 1.91, 2.12, 2.39, 2.73]
    ):
        x, y = a.ring((16 if r < 0.72 else 32 if r < 1.8 else 44) * scale).T
        x = x * r * 20.6
        y = y * r * np.where(y > 0, 13.6, 12.8) + 0.132 * x
        sel = (y < brow_arch(x) - 11.4 - 1.65 / scale) | (abs(x) > 47 + 2 / scale)
        sites.append(np.column_stack([x[sel], y[sel]]))
    # Fall off to a loose grid across cheek and temple.
    x, y = np.mgrid[-86 : 86 : 7 / scale, -82 : 96 : 7 / scale]
    hollow = (
        np.hypot(x / 20.6, (y - 0.132 * x) / np.where(y > 0.132 * x, 13.6, 12.8))
        > 2.73 + 0.24 / scale
    )
    sel = hollow & (
        (abs(x) > 47 + 3 / scale)
        | (y > brow_arch(x) + 27 + 4 / scale)
        | (y < brow_arch(x) - 11.4 - 3 / scale)
    )
    sites.append(np.column_stack([x[sel], y[sel]]))
    sites = np.vstack(sites)
    sites = sites[inside(sites, uv[rim])]
    start, end = uv[rim].transpose(1, 0, 2)
    delta = end - start
    q = sites[:, None, :] - start
    dist = np.clip((q * delta).sum(2) / (delta * delta).sum(1), 0, 1)
    sites = sites[
        np.linalg.norm(q - dist[:, :, None] * delta, axis=2).min(1) > (0.96 if game else 0.48)
    ]
    # Interpolate the unmodified skin and its color before displacing it.
    from scipy.interpolate import LinearNDInterpolator

    extra = LinearNDInterpolator(uv[base], pts[base])(sites)
    index = np.r_[np.unique(rim), len(pts) + np.arange(len(extra))]
    pts = np.vstack([pts, extra])
    uv = np.vstack([uv, sites])
    # Constrain the seam. Bisect any missing border chord on BOTH sides so
    # the new triangulation cannot leave a T-junction or an overlapping flap.
    for _ in range(10):
        metric = uv * np.array([0.79, 1.0])
        new = index[Delaunay(metric[index]).simplices]
        present = set(map(tuple, edges(new)))
        missing = [(i, j) for i, j in rim if (i, j) not in present]
        if not missing:
            break
        rim = [(i, j) for i, j in rim if (i, j) in present]
        for i, j in missing:
            m = len(pts)
            pts = np.vstack([pts, (pts[i] + pts[j]) / 2])
            uv = np.vstack([uv, (uv[i] + uv[j]) / 2])
            index = np.r_[index, m]
            rim.extend([(i, m), (j, m)])
            (k,) = np.flatnonzero((outer == i).any(1) & (outer == j).any(1))
            a0, b0, c0 = np.roll(outer[k], -np.argmax(outer[k] == i))
            if c0 == j:
                a0, b0, c0 = c0, a0, b0
            outer[k] = [a0, m, c0]
            outer = np.vstack([outer, [m, b0, c0]])
    else:
        raise ValueError("unresolved brow border")
    # Reject zero-area cells Qhull can report along the straight borders.
    area = np.linalg.det(metric[new[:, 1:]] - metric[new[:, :1]])
    inner = new[(area > 1.0e-7) & inside(metric[new].mean(1), metric[np.asarray(rim)])]
    return pts[np.vstack([outer, inner[:, ::-side]])]


def brow(tri, game):
    """Sculpt the frontal process and supraorbital hollow in the skin itself."""
    h, v, n, _ = brow_frame(tri)
    patch = ((abs(h) < 97) & (v > -94) & (v < 104) & (n > -72)).any(1) & (abs(tri[:, 0, 0]) > 1)
    piece = a.join([brow_grid(tri[patch & (tri[:, 0, 0] * s > 0)], game, s) for s in [1, -1]])
    pts, ids = np.unique(piece.reshape(-1, 9), axis=0, return_inverse=True)

    def relief(p):
        h, v, n, w = brow_frame(p)
        # Fit the existing moving lid precisely, including the deeper seat
        # under the lower rim. Past the contact, turn into the tear trough.
        ev = v - 0.132 * h
        r = np.hypot(h / 20.6, ev / np.where(ev > 0, 13.6, 12.8))
        low = a.smooth(5, -7, ev)
        seat = 11 - 0.009 * h * h - 0.004 * v * v - 12 * a.smooth(1.24 - 0.14 * low, 0.64, r)
        seat += 1.1 * bump((r - 1.54) / 0.42) + 1.32 * low * bump((r - 1.05) / 0.36)
        seat += 0.004 * h * h * a.smooth(1.45, 2.75, r)
        bag = low * bump((h - 4) / 21)
        lip = bump((r - 1.82) / 0.26) * bag
        crease = bump((r - 1.51) / 0.14) * bag
        duct = hill(h, v, -23, -6, 9, 3, 0.31)
        seat += 1.85 * lip - 0.95 * crease - 1.4 * duct * a.smooth(1.0, 1.4, r)
        orbit = a.smooth(-57, -34, n) * a.smooth(3.14, 1.37, r)
        roll = -6.9 + 3.1 * a.smooth(6, 31, h) + 3.8 * a.smooth(-12, -35, h)
        mask = (
            a.smooth(-11.65, roll, w)
            * a.smooth(5, 18, v)
            * a.smooth(54, 32, abs(h))
            * a.smooth(70, 49, v)
            * a.smooth(-58, -35, n)
        )
        # The low padded fold turns down around the canthus; a second, broader
        # crest runs out higher, separated by a narrowing compression wrinkle.
        f = w + 7.4 - 0.05 * h + 0.95 * bump((h + 12) / 9)
        pad = bump(f / 4.8) * bump((h + 3) / 23)
        bone = bump((w - 0.85) / 9.0) * bump((h + 5) / 37)
        seam = bump((f - 4.8 + 0.055 * h) / 1.94) * bump((h + 4) / 24)
        fold = bump((w - 4 + 0.09 * h) / 2.7) * bump((h + 11) / 19)
        hollow = hill(h, v, 12, 51, 27, 14, -0.18)
        d = 2.3 * pad + 4.1 * bone - 0.86 * seam - 0.5 * fold - 3.5 * hollow
        tint = 0.12 * pad + 0.07 * bone - 0.06 * seam - 0.042 * fold - 0.065 * hollow
        d = d * mask + (seat - n) * orbit
        tint = tint * mask + (0.14 * lip - 0.15 * crease - 0.13 * duct) * orbit
        # Narrow dark margin with an extension below each tear duct.
        dark = orbit * np.maximum(0.86 * duct, a.smooth(1.63, 1.04, r))
        return d[:, None], tint[:, None], dark

    mirror = np.column_stack([np.sign(pts[:, 0]), np.ones((len(pts), 2))])
    # Differentiate the displacement in the local frame, including the
    # compression along N where the orbital seat replaces the skull surface.
    p = pts[:, :3]
    normal = pts[:, 3:6]
    d, tint, dark = relief(p)
    slope = np.zeros_like(p)
    for axis in (H * mirror, V * mirror, N * mirror):
        slope += axis * (relief(p + 0.5 * axis)[0] - relief(p - 0.5 * axis)[0])
    normal[:] = a.unit(
        normal * (1 + ((slope * mirror) @ N)[:, None]) - slope * ((normal * mirror) @ N)[:, None]
    )
    p += d * N * mirror
    pts[:, 6:] = a.mix(pts[:, 6:], a.rgb("261a17"), dark) * (1 + tint)
    part = pts[ids.reshape(-1, 3)]
    return a.join([tri[~patch], part]), brow_guards(part, game)


def brow_guards(part, game):
    """Irregular supraorbital vibrissae, rooted on the actual displaced triangles."""
    part = part[part[:, 0, 0] > 0]
    h, v, _, _ = brow_frame(part)
    uv = np.stack([h, v], axis=2)
    a0 = uv[:, 0]
    inv = np.linalg.inv(uv[:, 1:] - a0[:, None, :])
    hairs = []
    # root h,v; offsets in the local orbital frame, in mm
    tufts = [
        (-12, 23, -11, 3, 9),
        (-3, 25, -15, 8, 17),
        (-1, 24, -12, 4, 13),
        (8, 25.5, 4, 7, 12),
        (13, 27, 11, 4, 9),
        (-14, 26, -6, 1, 5),
        (-5, 27, -8, 7, 9),
        (18, 25, 9, 2, 6),
    ]
    for i, (x, y, dh, dv, dn) in enumerate(tufts[: 5 if game else None]):
        b, c = np.einsum("ij,ijk->ik", [x, y] - a0, inv).T
        j = np.flatnonzero((b >= 0) & (c >= 0) & (b + c <= 1))[0]
        root = np.array([1 - b[j] - c[j], b[j], c[j]]) @ part[j, :, :3]
        reach = H * dh + V * dv + N * dn
        rows = []
        for t in [0, 0.34, 0.68, 1] if game else [0, 0.22, 0.45, 0.73, 1]:
            p = (
                root
                + t * reach
                - (1 - t) * N * 1.3
                + t * (1 - t) * (6.6 * V + 4 * N - H * 0.3 * dh)
            )
            r = (0.165 - 0.119 * t) * (1 + 0.15 * np.cos(i * 2.1))
            rows.append((p, r, r * 0.84, a.grad(t, 0, "523123", 0.45, "935f40", 1, "c1976d")))
        hairs.append(a.tube(rows, H, 3 if game else 5))
    return a.join(hairs)


def whiskers(game, tt, aa, q):
    """Vibrissae rooted on the same parametric surface as the lip rolls."""
    result = []
    # Two fans off the lateral cheek, a short pointing group on the upper
    # lip and a scattered fringe beneath the chin. All are outside the
    # retessellated vestibules. Interpolate each actual root triangle.
    for k, count in enumerate([5, 3, 3, 2] if game else [14, 9, 7, 5]):
        for i in range(count):
            f = i / (count - 1)
            jitter = np.cos(2.78 * i + k)
            t = [126 + 20 * f, 131 + 15 * f, 150.4 + 0.83 * jitter + 1, 148 + 0.8 * jitter][k]
            ang = [1.86 + 0.14 * jitter, 2.67 + 0.14 * jitter, 0.43 + 1.35 * f, 2.72 + 0.32 * f][k]
            j = np.interp(t, tt, np.arange(len(tt)))
            l = np.interp(ang, aa, np.arange(len(aa)))
            row, col = int(j), int(l)
            u = j - row
            v = l - col
            a0, b = q[row, col : col + 2]
            d, c = q[row + 1, col : col + 2]
            du, dv = (c - b, b - a0) if v > u else (d - a0, c - d)
            start = a0 + u * du + v * dv
            normal = a.unit(np.cross(dv, du))
            reach = 21 + 7 * np.sin(3.67 * i + 1.13 * k) + 5 * f
            direction = [
                [1, -0.12 - 0.25 * jitter, 0.4 - f + 0.21 * np.sin(i * 1.4)],
                [0.52, -0.95 - 0.31 * jitter, 0.43 - 0.68 * f],
                [0.24 + f, -0.53 - 0.18 * jitter, -1 + 0.6 * f],
                [0.45 - 0.37 * f, -1, -0.09 - 0.28 * jitter],
            ][k]
            direction = a.unit(direction + 0.36 * normal)
            base = start - 1.5 * direction
            mid = start + 0.54 * reach * direction + normal * 1.2
            tip = start + reach * direction - Y * (2.4 + 1.8 * (k % 2))
            result.append(
                a.tube(
                    [
                        (base, 0.32, 0.29, "352723"),
                        (mid, 0.23, 0.185, "473833"),
                        (tip, 0.085, 0.07, "726158"),
                    ],
                    Z,
                    3 if game else 4,
                )
            )
    return a.join(result)


def optic(game):
    """Independent convex corneal patch and posterior globe with a common rim.

    Project iris pigment onto the dry mesh under the PBR reflection rather
    than stacking translucent shells. No painted highlights. EYE stays at the
    existing joint, NOT the centre of a sphere. All coordinates in mm.
    """
    count = 28 if game else 64
    xy = a.ring(count)
    x, y = xy.T
    az = np.arctan2(y, x)
    rim = xy * LIMBUS
    pupil = xy * PUPIL
    # Very low contrast irregular granula along the upper pupil margin.
    pupil[:, 1] -= (
        (0.38 + 0.24 * np.cos(az * 19))
        * a.smooth(0.36, 0.82, y)
        * a.smooth(0.98, 0.65, abs(y - 0.97))
        * (abs(x) > 0.045)
    )

    def sag(uv):
        h, v = uv.T
        r2 = np.sum((uv / LIMBUS) ** 2, axis=1)
        return APEX - h * h / (2 * 18.4) - v * v / (2 * 17.3) - 0.42 * r2**2

    rings = []
    colors = []

    def add(uv, dz, c):
        rings.append(EYE + np.outer(uv[:, 0], H) + np.outer(uv[:, 1], V) + np.outer(dz, N))
        colors.append(np.broadcast_to(c, (count, 3)))

    for t in [0.05, 0.6, 0.96] if game else [0.025, 0.25, 0.46, 0.64, 0.80, 0.91, 0.97]:
        q = t * pupil
        add(q, sag(q), a.rgb("070608"))
    fibers = (
        0.99 + 0.04 * np.cos(21 * az) + 0.035 * np.sin(37 * az + 0.74) - 0.22 * np.clip(y, 0, 1)
    )[:, None]
    for t in (
        [0.05, 0.29, 0.63, 0.88, 1.0]
        if game
        else [0, 0.045, 0.12, 0.23, 0.36, 0.51, 0.64, 0.74, 0.84, 0.91, 0.96, 1.0]
    ):
        q = pupil * (1 - t) + t * rim
        pigment = a.grad(
            t, 0, "0a0808", 0.12, "0f0c0b", 0.58, "130f0d", 0.84, "100d0c", 1, "0c0b0c"
        )
        add(q, sag(q), pigment * fibers)
    last = len(rings) - 1
    # Elliptical equator narrows smoothly to an independent rear pole.
    equator = np.array([22.3, 21.7])
    mid = APEX - DEPTH * 0.5
    edge = np.arcsin(LIMBUS / equator)
    for u in np.linspace(0, 1, 6 if game else 13)[1:]:
        rad = equator * np.sin(edge + (np.pi * 0.5 - edge) * u)
        dz = mid + (sag(rim) - mid) * np.cos(np.pi * 0.5 * u) * (1 - 0.32 * u)
        add(xy * rad, dz, a.grad(u, 0, "0c0b0c", 0.18, "130f10", 0.48, "261e1c", 1, "3c302b"))
    for angle in np.linspace(0.0, 1.544, 6 if game else 15)[1:]:
        add(
            xy * equator * np.cos(angle),
            np.full(count, mid - DEPTH * 0.5 * np.sin(angle)),
            a.rgb("3c302b"),
        )
    tri = a.shell(rings, colors)
    # A single watertight assembly, with a separate material for the visible cap.
    ids = np.arange(len(tri))
    cap = (ids < last * count * 2) | ((ids >= len(tri) - 2 * count) & (ids % 2 == 0))
    p = tri[:, :, :3] - EYE
    h = p @ H
    v = p @ V
    r2 = (h / LIMBUS[0]) ** 2 + (v / LIMBUS[1]) ** 2
    # Match analytic normals on both sides of the limbus to avoid a dry ring.
    analytic = a.unit(
        N
        + (h / 18.4 + 1.68 * h * r2 / LIMBUS[0] ** 2)[..., None] * H
        + (v / 17.3 + 1.68 * v * r2 / LIMBUS[1] ** 2)[..., None] * V
    )
    blend = a.smooth(1.56, 1.001, r2) * a.smooth(10, 17, p @ N)
    tri[:, :, 3:6] = a.unit(a.mix(tri[:, :, 3:6], analytic, blend))
    return tri[cap], tri[~cap]


def _lid_arc(t, up):
    # The medial tear duct lies low; the hood peaks ahead of the pupil and
    # descends into a short temporal corner. The lower bowl is deeper aft.
    fall = np.maximum(0, 1 - t * t)
    base = TILT * t - 0.085 * a.smooth(-0.64, -1, t)
    arc = (
        UP * fall**0.63 * (1 - 0.52 * t - 0.08 * t * t)
        if up > 0
        else -DOWN * fall**0.55 * (1 + 0.43 * t + 0.11 * t * t)
    )
    return base + arc, base - 0.092 * fall


def _lid_edge(t, up):
    angle, _ = _lid_arc(t, up)
    # Allow for radial shrinkage under the two-bone skin blend at closure.
    radius = 27.25 - t * t + (0.43 * np.sqrt(np.maximum(0, 1 - t * t)) if up > 0 else 0)
    r = np.sqrt(radius**2 - (WIDTH * t) ** 2)
    return r * np.sin(angle), r * np.cos(angle)


def _lid_seat(t, up):
    h = t * (WIDTH + 5)
    return 0.132 * h + (16.4 if up > 0 else -15.4) * np.sqrt(np.maximum(0, 1 - t * t))


def _lid_socket(game):
    # Transfer the actual skin shading at the seam, including the coarser
    # interpolation of the game mesh. Work on the tiny forward facing patch
    # in the orbital tangent plane; no extra seam pieces or material layers.
    skin = head(game)[0]
    q = skin[:, :, :3] - EYE
    skin = skin[((abs(q @ H) < 32) & (abs(q @ V) < 26) & (q @ N > 0)).any(1)]
    edge = skin[:, 1:, :3] - skin[:, :1, :3]
    skin = skin[np.cross(edge[:, 0], edge[:, 1]) @ N > 1.0e-8]
    p = skin[:, 0]
    u = skin[:, 1] - p
    v = skin[:, 2] - p
    x, y = (p[:, :3] - EYE) @ H, (p[:, :3] - EYE) @ V
    dx, dy = u[:, :3] @ H, u[:, :3] @ V
    ex, ey = v[:, :3] @ H, v[:, :3] @ V
    det = dx * ey - dy * ex

    def project(h, k):
        a = h[:, None] - x
        b = k[:, None] - y
        i = (a * ey - b * ex) / det
        j = (b * dx - a * dy) / det
        m = np.argmin(np.maximum.reduce([-i, -j, i + j - 1]), axis=1)
        at = (np.arange(len(m)), m)
        return p[m] + i[at][:, None] * u[m] + j[at][:, None] * v[m]

    return project


def eyes(game):
    cap, globe = optic(game)
    yield "eye", "eye", cap
    yield "globe", "globe", globe
    # Sections: fraction to socket, upper/lower relief (mm), tint. The free
    # edges turn under the globe. Preserve a narrow lower meniscus and a tiny
    # recessed line beneath the high projecting fold, also on the game mesh.
    lining = [
        (0, 0, 0, "0b090a", "0b090a"),
        (0, 0, 0, "100d0f", "191619"),
        (0.035, 0.28, 0.24, "151113", "39363a"),
        (0.095, 0.37, 0.30, "20191a", "231f21"),
        (0.21, 0.46, 0.32, "241a19", "1d1717"),
        (0.31, 0.55, 0.23, "211817", "171213"),
        (0.375, 0.58, 0.28, "1c1414", "1c1515"),
        (0.402, 0.77, 0.33, "211716", "201717"),
        (0.45, 1.13, 0.44, "271c19", "251a18"),
        (0.53, 1.37, 0.59, "312420", "281c19"),
        (0.64, 1.24, 0.71, "2c201b", "281b18"),
        (0.86, 0.79, 0.43, "261a17", "261a17"),
        (0.97, 0.15, 0.09, "261a17", "261a17"),
        (1.19, -2, -2, "261a17", "261a17"),
    ]
    if game:
        lining = [lining[i] for i in [0, 1, 2, 3, 5, 6, 9, 11, 12, 13]]
    project = _lid_socket(game)
    t = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 23 if game else 43))
    for up in [1, -1]:
        y, z = _lid_edge(t, up)
        seat = _lid_seat(t, up)
        depth = 23.55 - 0.009 * ((WIDTH + 5) * t) ** 2 - 0.004 * seat**2
        pts = []
        colors = []
        blends = []
        matches = []
        side = a.smooth(0.68, 1, abs(t))
        for i, (s, high, low, top, bottom) in enumerate(lining):
            xx = (WIDTH + s * 5) * t
            yy = y + s * (seat - y)
            relief = high * (1 - 0.34 * t * a.smooth(0.39, 0.53, s)) if up > 0 else low
            zz = z + s * (depth - z) + relief * (1 - t * t) - 2.8 * t * t * a.smooth(0.63, 1.25, s)
            if i == 0:
                k = np.sqrt((24.3**2 - xx**2) / (yy**2 + zz**2))
                yy *= k
                zz *= k
            skin = project(xx, yy)
            skin_z = (skin[:, :3] - EYE) @ N
            # Tuck the last stationary rings under the socket, even where
            # the coarse cheek drops between samples of the brow.
            if s > 0.9:
                zz = np.minimum(zz, skin_z - 1.2)
            pts.append(EYE + xx[:, None] * H + yy[:, None] * V + zz[:, None] * N)
            gap = zz - skin_z
            fade = a.smooth(0.46, 0.79, s) if up > 0 else a.smooth(0.23, 0.54, s)
            blend = np.maximum(fade, a.smooth(2.5, 0.65, gap) * a.smooth(0.09, 0.27, s))
            blend = np.maximum(blend, side * a.smooth(0.015, 0.14, s))
            tint = a.mix(a.rgb(top if up > 0 else bottom), a.rgb("261a17"), side)
            colors.extend(a.mix(tint, skin[:, 6:9], blend))
            blends.extend(blend)
            matches.extend(skin[:, 3:6])
        faces = []
        n = len(t)
        for i in range(len(pts) - 1):
            for j in range(n - 1):
                b = n * i + j
                faces.extend([[b, b + n, b + n + 1], [b, b + n + 1, b + 1]])
        faces = np.array(faces)[:, ::up]
        tri = a.surface(np.vstack(pts), faces, colors)
        tri[:, :, 3:6] = a.unit(
            a.mix(tri[:, :, 3:6], np.array(matches)[faces], np.array(blends)[faces])
        )
        yield "lid" if up == 1 else "lower", "velvet", tri
    yield "lash", "dark", lashes(game)


def lashes(game):
    # Fine, swept hairs rather than a rigid fan; lengths and droop vary in
    # small groups, fading before either canthus. Root under the folded edge.
    fan = []
    for i, t in enumerate(np.linspace(-0.79, 0.86, 41 if game else 75)):
        t += (0.009 if game else 0.005) * np.sin(i * 1.31)
        y, z = _lid_edge(t, 1)
        root = EYE + t * WIDTH * H + (y + 0.48 + 0.19 * np.sin(i * 2.43)) * V + (z - 0.56) * N
        reach = (6.85 + 1.19 * np.sin(i * 2.32) + 0.84 * np.sin(i * 0.83)) * (
            1 - 0.68 * t * t + 0.13 * t
        )
        sweep = 0.17 + 0.40 * t + (0.083 if game else 0.05) * np.sin(i * 0.72)
        drop = 1.79 + 0.86 * np.cos(i * 2.21) + 0.57 * np.cos(i * 0.88)
        width = (0.18 if game else 0.125) * (1 + 0.15 * np.sin(i * 1.53))
        rows = []
        for f, w, c in [
            (0, 1.0, "211613"),
            (0.34, 0.94, "261916"),
            (0.64, 0.69, "34211a"),
            (1, 0.15, "482d1e"),
        ]:
            if game and f == 0.34:
                continue
            q = root + reach * f * (N + (sweep + 0.055 * f) * H) - V * (drop * f**1.9 + 0.27 * f)
            rows.append((q, width * w, width * w * 0.74, c))
        fan.append(a.tube(rows, H, 3))
    return a.join(fan)


def nostril(game, q, c, tt, aa):
    from model.nares import sculpt

    return sculpt(game, q, c, tt, aa, NOSE, A, B, M)


def ear(game):
    # Width/rake follow a tapered, fluted leaf on a slightly splayed axis.
    rows = np.array(
        [
            [-22, 0, -6, 25, 22],
            [1, 0, 0, 34, 26],
            [26, 3, -16, 40, 25],
            [57, 10, -33, 42, 21],
            [84, 14, -49, 40, 18],
            [111, 17, -62, 32, 15],
            [135, 18, -73, 17, 10],
            [143, 17, -74, 8, 6],
            [146, 16, -74, 2, 2],
        ]
    )
    if not game:
        rows = CubicSpline(np.arange(len(rows)), rows)(np.linspace(0, len(rows) - 1, 27))
    x, y = a.ring(12 if game else 28).T
    ear = []
    colors = []
    for h, xo, zo, w, d in rows:
        cavity = a.smooth(2, 56, h) * a.smooth(145, 102, h) * a.smooth(0.22, 0.94, y)
        z = (
            y * d
            - 1.32 * d * cavity
            + 2.5 * bump((y - 0.41) / 0.2) * a.smooth(5, 45, h) * a.smooth(146, 121, h)
        )
        right = a.unit([1, 0, 0.38])
        front = a.unit([0.38, -0.42, -1])
        turn = a.smooth(18, 126, h)
        ear.append(
            EAR
            + [xo + 5 * turn, h, zo - 4 * turn]
            + 0.93 * w * x[:, None] * right
            + z[:, None] * front
        )
        c = a.grad(h, -20, "773616", 26, "8a4626", 67, "66331b", 111, "442417", 140, "231918")
        c = a.mix(
            c,
            a.rgb("a5623d"),
            0.4 * bump((y - 0.38) / 0.17) * a.smooth(0, 30, h) * a.smooth(143, 103, h),
        )
        colors.append(a.mix(c, a.rgb("291d19"), cavity**0.84))
    return a.shell(ear, colors)


def parts(game):
    skin, feelers = head(game)
    yield "head", "coat", skin
    for name, mat, tri in [*eyes(game), ("ear", "coat", ear(game)), ("whisker", "dark", feelers)]:
        yield name + "R", mat, tri
        yield name + "L", mat, a.mirror(tri)
