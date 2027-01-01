"""Cairn's forelimbs. Bind-space centimetres; R is +X and forward is -Z.

The continuous pelt carries the whole load silhouette. Closed, buried-root
ridges give it long flowing lock shapes before the shared groom is applied.
"""

from functools import lru_cache

import numpy as np
from rig import SEED, bones
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn import anatomy as a

TAU = 2 * np.pi
# y, x, z, medial-lateral radius, front-back radius. Upward station order.
_ARM = np.array(
    [
        (113, 529, -401, 23, 24),
        (135, 529, -387, 64, 62),
        (176, 529, -362, 106, 96),
        (224, 534, -332, 119, 123),
        (290, 543, -287, 139, 143),
        (373, 553, -224, 158, 151),
        (446, 550, -171, 155, 156),
        (517, 541, -118, 142, 147),
        (580, 533, -79, 121, 128),
        (626, 524, -57, 116, 120),
        (687, 505, -63, 131, 139),
        (754, 476, -88, 159, 166),
        (828, 451, -119, 177, 181),
        (900, 414, -153, 197, 192),
        (971, 378, -171, 205, 196),
        (1020, 361, -170, 191, 184),
        (1082, 347, -163, 154, 160),
        (1135, 335, -153, 109, 123),
        (1172, 324, -153, 55, 62),
        (1189, 319, -151, 5, 6),
    ]
)
_SECTION = PchipInterpolator(_ARM[:, 0], _ARM[:, 1:], axis=0)
_Z = np.array([0.0, 0.0, 1.0])
_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])


def _uv(angle):
    return np.stack((np.cos(angle), np.zeros_like(angle), -np.sin(angle)), axis=-1)


def _body(y, th):
    y, th = np.broadcast_arrays(y, th)
    x, z, w, d = np.moveaxis(_SECTION(y), -1, 0)
    ct, st = np.cos(th), np.sin(th)
    # Muscle lobes and broad-length growth ridges remain present in Game.
    twists = th - 0.28 * np.sin(y * 0.007 + th * 2) - 0.0025 * y
    lobes = (
        0.035 * np.cos(3 * th - 0.007 * y)
        + 0.028 * np.sin(2 * th + 0.013 * y)
        + 0.012 * np.cos(6 * th + 0.017 * y)
    ) * a.smooth(152, 250, y)
    ridges = 2.5 * np.sin(17 * twists + 0.012 * y) + 1.4 * np.cos(28 * twists - 0.024 * y)
    ridges *= a.smooth(136, 250, y) * (1 - a.smooth(1120, 1188, y))
    # A longer taper on the dorsal hand, short on the back/medial wrist.
    cuff = 9 * np.sin(9 * th + 0.4) + 5 * np.sin(15 * th - 0.4)
    yy = y + cuff * (1 - a.smooth(112, 199, y))
    return np.stack(
        (x + (w * (1 + lobes) + ridges) * ct, yy, z - (d * (1 + lobes) + ridges) * st), axis=-1
    )


def _coat(y, th, strand=0.0):
    # Copper spills low on the outside/front and stops high at the armpit.
    front_out = np.cos(th - 0.50)
    copper_edge = 802 - 94 * front_out + 23 * np.sin(4 * th + 0.5) + 23 * np.cos(8 * th - 0.013 * y)
    copper = a.smooth(-48, 56, y - copper_edge)
    shade = np.clip(
        0.51
        + 0.13 * np.cos(th - 0.8)
        + 0.11 * np.sin(10 * th + y * 0.021)
        + 0.08 * np.sin(17 * th - y * 0.027)
        + 0.08 * np.cos(y * 0.093 + 22 * th)
        + strand,
        0,
        1,
    )
    charcoal = a.grad(shade, 0.0, "191b23", 0.5, "272934", 1.0, "404351")
    mane = a.grad(shade, 0.0, "583027", 0.55, "9c5135", 1.0, "bd7050")
    # A deep umber wrist root makes the transition to exposed hide quiet.
    down = (1 - a.smooth(144, 224, y)) * 0.65
    return a.mix(a.mix(charcoal, mane, copper), a.rgb("352b2a"), down)


def _limb(game):
    n, m = (26, 34) if game else (42, 61)
    # Dense round shoulder/wrist endings and even spacing elsewhere.
    s = np.linspace(0, 1, m)
    ys = 113 + (1189 - 113) * (0.78 * s + 0.22 * (1 - np.cos(np.pi * s)) * 0.5)
    th = np.arange(n) * TAU / n
    yy, tt = np.meshgrid(ys, th, indexing="ij")
    return a.shell(_body(yy, tt), _coat(yy, tt))


def _locks(game, mane):
    # The Game version uses its own sparser, wider layout, not face decimation.
    rng = np.random.default_rng(SEED + (22 if mane else 867))
    strata = (
        (
            [(1114, 5), (1038, 6), (956, 6), (882, 5), (791, 4)]
            if game
            else [(1140, 7), (1091, 9), (1030, 11), (966, 11), (897, 11), (828, 10), (761, 8)]
        )
        if mane
        else (
            [(649, 5), (547, 5), (450, 4), (346, 4), (247, 3)]
            if game
            else [(701, 7), (630, 8), (560, 9), (491, 9), (415, 9), (338, 8), (262, 8), (210, 5)]
        )
    )
    n = (6 if mane else 5) if game else (8 if mane else 7)
    profile = (
        np.array([0.012, 0.24, 0.53, 0.80, 0.984])
        if game
        else np.array([0.009, 0.18, 0.34, 0.52, 0.73, 0.90, 0.988])
    )
    if not mane:
        profile = profile[np.arange(len(profile)) != 1]
    rcos, rsin = a.ring(n).T
    # Cap tiny first/last sections; among other things this keeps locks bakeable.
    profile_width = np.interp(
        profile,
        [0.0, 0.12, 0.33, 0.55, 0.74, 0.90, 1.0],
        [0.02, 0.56, 0.95, 1.0, 0.75, 0.40, 0.023],
    )
    pieces = []
    for j, (height, count) in enumerate(strata):
        for k in range(count):
            th0 = TAU * (k + (0.47 if j % 2 else 0.0) + rng.uniform(-0.32, 0.32)) / count
            y0 = height + rng.uniform(-23, 24)
            # Fine hidden layers avoid excessive buildup where arm enters torso.
            outer = 0.5 + 0.5 * np.cos(th0 - 0.5)
            if mane:
                long = rng.uniform(99, 177) + outer * rng.uniform(17, 82)
                long *= 1 - 0.35 * (1 - outer) * (1 - a.smooth(828, 970, y0))
                width = rng.uniform(17, 29) * (1.25 if game else 1.0)
                raise_top = rng.uniform(9, 17) + 7 * outer
                stroke = -0.18 * np.sin(th0 - 0.15) + rng.uniform(-0.33, 0.33)
            else:
                long = rng.uniform(72, 136)
                width = rng.uniform(13, 22) * (1.20 if game else 1.0)
                raise_top = rng.uniform(7, 14)
                stroke = 0.37 + rng.uniform(-0.23, 0.24)
            long = min(long, y0 - 136)
            y = y0 - long * profile
            p = profile
            th = (
                th0
                + stroke * p
                + rng.uniform(-0.29, 0.28) * np.sin(np.pi * p)
                + 0.13 * np.sin(2 * np.pi * p) * outer
            )
            radius = _SECTION(y)[:, 2:].mean(axis=-1)
            theta = th[:, None] + (width / radius * profile_width)[:, None] * rcos
            emergence = np.interp(p, [0.0, 0.16, 0.43, 0.71, 0.91, 1.0], [-7, -4, 1, 3, 5, 9])
            depth = raise_top * profile_width
            heightfield = emergence[:, None] + depth[:, None] * (rsin - 0.27 * rcos**2)
            # Small crescent hooks escape the surface, then taper to their tips.
            rings = _body(y[:, None], theta) + heightfield[..., None] * _uv(theta)
            rings[..., 1] = _body(y, th)[:, 1, None]
            tone = (
                rng.uniform(-0.20, 0.23) + 0.13 * rsin + 0.065 * np.sin(rcos * 10 + 4 * p[:, None])
            )
            colors = _coat(y[:, None], theta, tone)
            if mane:
                # The longest oxidized locks retain copper past the body edge.
                edge = a.smooth(675, 825, y0) * a.smooth(610, 725, y[:, None])
                shade = np.clip(0.47 + tone + 0.14 * outer + 0.11 * np.sin(p[:, None] * 4), 0, 1)
                copper = a.grad(shade, 0.0, "583027", 0.55, "9c5135", 1.0, "bd7050")
                colors = a.mix(colors, copper, edge * 0.87)
            pieces.append(a.shell(rings, colors))
    return a.join(pieces)


def _grit(p):
    x, y, z = np.moveaxis(p, -1, 0)
    return (
        0.43 * np.sin(x * 0.35 + z * 0.26 + np.sin(y * 0.32))
        + 0.30 * np.sin(z * 0.37 - y * 0.51 + x * 0.17)
        + 0.27 * np.sin(x * 0.84 + y * 0.57 - z * 0.36)
    )


def _hide(p, crease=0.0, lifted=0.0):
    x, y, z = np.moveaxis(p, -1, 0)
    t = (
        0.64
        + 0.17 * _grit(p)
        + 0.094 * np.cos(0.113 * x - 0.076 * y) * np.cos(0.201 * z + 0.214 * x)
    )
    t += lifted - 0.39 * crease
    return a.grad(t, 0.0, "241e1f", 0.53, "453a36", 0.81, "65574e", 1.0, "806d5d")


def _palm(game):
    # Surface sculpt: converging tendons high on the hand, transverse folds
    # across the metacarpal arch. Fingers have an independent curved path.
    stops = np.array(
        [
            (34, 529, -392, 33, 23),
            (46, 532, -400, 77, 38),
            (63, 532, -397, 102, 52),
            (89, 531, -393, 116, 59),
            (111, 529, -391, 116, 63),
            (130, 527, -385, 110, 65),
            (151, 527, -375, 98, 72),
            (182, 529, -359, 82, 73),
            (202, 529, -351, 61, 62),
            (222, 529, -344, 13, 15),
        ]
    )
    y = np.linspace(34, 222, 15 if game else 33)[:, None]
    th = np.arange(20 if game else 36) * TAU / (20 if game else 36)
    c, s = np.cos(th), np.sin(th)
    x0, z0, w, d = PchipInterpolator(stops[:, 0], stops[:, 1:], axis=0)(y[:, 0]).T[:, :, None]
    x = x0 + w * c
    z = z0 - d * s
    xyz = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    dorsal = a.smooth(0.12, 0.8, s)
    band = (1 - a.smooth(136, 205, y)) * a.smooth(43, 71, y)
    tendons = (np.cos((x - 528) * 0.117 + 0.45 * np.sin(y * 0.038)) ** 3) * band * (dorsal * 3.2)
    waves = (0.72 * np.sin((x - 529) * 0.059) + 0.28 * np.cos((x - 529) * 0.126)) * 7
    f = sum(
        np.exp(-(((y - (h + waves * amp)) / wid) ** 2))
        for h, amp, wid in [(85, 0.85, 2.1), (104, -0.65, 2.6), (122, -0.83, 2.7), (139, 0.66, 2.3)]
    )
    f *= band * (0.24 + 0.76 * dorsal)
    bump = tendons - f * 3.3 + _grit(xyz) * (1.5 if not game else 0.72)
    return a.shell(xyz + bump[..., None] * _uv(th), _hide(xyz, f, 0.035 * tendons))


# Offset from wrist X, radius scale, slight fan/yaw, planting Z. Index to pinky.
_DIGITS = [(-81, 1.04, -8, -435), (-24, 1.12, -2, -441), (34, 1.06, 3, -436), (87, 0.90, 8, -424)]


def _curl_relief(delta, velocity, curvature):
    # Limit only the inner bend where adjacent cross sections would pinch.
    tangent = a.unit(velocity)
    curvature -= tangent * np.sum(curvature * tangent, axis=-1, keepdims=True)
    inner = a.unit(curvature)
    radius = np.sum(velocity**2, axis=-1) / np.maximum(1e-9, np.linalg.norm(curvature, axis=-1))
    offset = np.sum(delta * inner, axis=-1)
    ratio = np.maximum(0.0, offset / radius)
    corrected = np.where(ratio > 0.46, 0.46 + 0.22 * np.tanh((ratio - 0.46) / 0.22), ratio)
    return delta - (radius * (ratio - corrected))[..., None] * inner


def _digit(game, i):
    off, scale, fan, contact = _DIGITS[i]
    # y-z profile continually rounds over the loaded middle phalanx, then
    # hooks up and back behind it.
    path = np.array(
        [
            (0.0, -8, 119, 31, 16, 17),
            (0.12, -5, 100, 1, 25, 24),
            (0.24, -1, 76, -19, 28, 25),
            (0.37, 0, 53, -29, 29, 25),
            (0.48, 1, 34, -25, 28, 25),
            (0.60, 2, 24, -7, 27, 24),
            (0.69, 2, 23, 9, 26, 22),
            (0.79, 2, 28, 27, 24, 20),
            (0.89, 1, 40, 36, 22, 18),
            (0.965, 0, 51, 33, 17, 14),
            (1.0, -1, 55, 29, 10, 9),
        ]
    )
    path[:, 1] = 529 + off + path[:, 1] + fan * a.smooth(0, 0.72, path[:, 0])
    path[:, 3] += contact
    path[:, 4:6] *= scale
    path[:, 2] += (np.array([2.0, 1.0, 0.0, -8.0])[i]) * a.smooth(0.8, 0, path[:, 0])
    spline = CubicSpline(path[:, 0], path[:, 1:], axis=0, bc_type="natural")
    t = (
        np.array([0.0, 0.13, 0.238, 0.318, 0.410, 0.484, 0.57, 0.63, 0.69, 0.77, 0.86, 0.94, 1.0])
        if game
        else np.array(
            [
                0.0,
                0.075,
                0.14,
                0.181,
                0.211,
                0.236,
                0.26,
                0.287,
                0.313,
                0.35,
                0.38,
                0.41,
                0.436,
                0.462,
                0.486,
                0.515,
                0.543,
                0.568,
                0.60,
                0.63,
                0.66,
                0.69,
                0.72,
                0.75,
                0.79,
                0.83,
                0.87,
                0.915,
                0.956,
                1.0,
            ]
        )
    )
    th = np.arange(12 if game else 26) * TAU / (12 if game else 26)

    def calc(u, theta):
        u, theta = np.broadcast_arrays(u, theta)
        p = spline(u)
        tangent = a.unit(spline.derivative()(u)[..., :3])
        outward = a.unit(np.cross(tangent, _X))
        width = np.cross(outward, tangent)
        co, si = np.cos(theta), np.sin(theta)
        # Subtle superellipse: weight-bearing sides flatten, corners stay soft.
        fac = 1 + 0.092 * (1 - np.cos(4 * theta))
        # Small asymmetries in deep transverse skin folds, cut into the solid.
        dorsal = a.smooth(0.00, 0.82, -si)
        xoff = np.cos(theta) * (0.013 + 0.010 * np.sin(u * 19))
        fold = sum(
            np.exp(-(((u - g - xoff) / s) ** 2)) * d
            for g, s, d in [
                (0.235, 0.017, 0.83),
                (0.313, 0.018, 0.96),
                (0.413, 0.016, 0.87),
                (0.485, 0.016, 0.95),
                (0.57, 0.012, 0.63),
                (0.742, 0.014, 0.86),
                (0.822, 0.015, 0.54),
            ]
        )
        fold *= 0.38 + 0.62 * dorsal
        crest = (
            sum(np.exp(-(((u - g + xoff * 0.3) / 0.034) ** 2)) for g in [0.25, 0.32, 0.45, 0.51])
            * 0.58
            * dorsal
        )
        normal = co[..., None] * width + si[..., None] * outward
        q = p[..., :3] + fac[..., None] * (
            co[..., None] * width * p[..., 3, None] + si[..., None] * outward * p[..., 4, None]
        )
        q += (
            normal
            * (crest - (2.15 if game else 3.4) * fold + (0.53 if game else 1.15) * _grit(q))[
                ..., None
            ]
        )
        q = p[..., :3] + _curl_relief(q - p[..., :3], spline(u, 1)[..., :3], spline(u, 2)[..., :3])
        return q, normal, tangent, width, fold

    rings, _, _, _, folds = calc(t[:, None], th)
    anchor = rings[:, :, 1].min()
    # Pin just the load-bearing underside: maintain exact attachment above it.
    rings[:, :, 1] -= anchor * (1 - a.smooth(26.0, 83.0, rings[:, :, 1]))
    col = _hide(rings, folds, 0.025 * np.sin(t[:, None] * 14.0))
    digit = a.shell(rings, col)
    # The nail plate is tucked along the folded tip, not on the forward knuckle.
    pt, norm, axial, lateral, _ = calc(0.854, 1.63 * np.pi)
    pt[1] -= anchor * (1 - a.smooth(26.0, 83.0, pt[1]))
    nail = _nail(pt, norm, axial, lateral, 13.1 * scale, 12.6 * scale, game)
    return digit, nail


def _nail(pt, out, axis, side, width, length, game):
    # Longitudinal convex dense keratin with a low-key free edge. Set into skin.
    axis = a.unit(axis - np.dot(axis, out) * out)
    side = np.cross(out, axis)
    u, v = a.ring(10 if game else 16).T
    rings = []
    cols = []
    for t in np.linspace(-0.98, 0.98, 4 if game else 7):
        r = np.sqrt(1 - t * t) * (1 + 0.10 * t)
        rings.append(
            pt
            + t * length * axis
            + (r * width * u)[:, None] * side
            + (-0.45 - 4.2 * t * t + r * 3.6 * v)[:, None] * out
        )
        tint = np.clip(0.37 + 0.34 * v + 0.20 * t + 0.061 * np.sin(u * 32), 0, 1)
        cols.append(a.grad(tint, 0.0, "312c2c", 0.48, "574c45", 1.0, "86766a"))
    return a.shell(rings, cols)


def _thumb(game):
    # Medial thumb folds away from the ground and opposes the index.
    stops = np.array(
        [
            (0.0, 446, 135, -377, 21, 22),
            (0.17, 420, 109, -398, 26, 29),
            (0.34, 404, 89, -420, 27, 26),
            (0.52, 399, 69, -427, 24, 22),
            (0.70, 406, 58, -423, 20, 20),
            (0.88, 423, 63, -407, 18, 17),
            (1.0, 430, 69, -396, 10, 12),
        ]
    )
    fn = CubicSpline(stops[:, 0], stops[:, 1:], axis=0, bc_type="natural")
    ts = np.linspace(0, 1, 16 if game else 25)
    p = fn(ts)
    axis = a.unit(fn.derivative()(ts)[:, :3])
    out = a.unit(np.cross(axis, _Z))
    side = np.cross(out, axis)
    co, si = a.ring(16 if game else 22).T
    folds = sum(
        np.exp(-(((ts[:, None] - x + 0.013 * co) / 0.018) ** 2))
        for x in [0.30, 0.40, 0.59, 0.67, 0.83]
    )
    direction = side[:, None] * co[None, :, None] + out[:, None] * si[None, :, None]
    rings = (
        p[:, None, :3]
        + side[:, None] * (co[None, :] * p[:, 3, None])[..., None]
        + out[:, None] * (si[None, :] * p[:, 4, None])[..., None]
    )
    rings += direction * (_grit(rings) * 0.73 - 2.4 * folds)[..., None]
    ctr = p[:, None, :3]
    rings = ctr + _curl_relief(rings - ctr, fn(ts, 1)[:, None, :3], fn(ts, 2)[:, None, :3])
    skin = a.shell(rings, _hide(rings, folds))
    t = 0.89
    p = fn(t)
    axis = a.unit(fn.derivative()(t)[:3])
    k = a.unit(np.cross(axis, _Z))
    side = np.cross(k, axis)
    out = a.unit(0.69 * k + 0.72 * side)
    return skin, _nail(p[:3] + out * 15.8, out, axis, side, 11.6, 11.0, game)


@lru_cache(maxsize=2)
def _right(game):
    result = [
        ("pelt", "fur", _limb(game)),
        ("mantle", "fur", _locks(game, True)),
        ("sweeps", "fur", _locks(game, False)),
        ("hand", "skin", _palm(game)),
    ]
    for i, finger in enumerate(("index", "middle", "ring", "little")):
        digit, nail = _digit(game, i)
        result.extend(((finger, "skin", digit), (finger + "_nail", "nail", nail)))
    thumb, nail = _thumb(game)
    return result + [("thumb", "skin", thumb), ("thumb_nail", "nail", nail)]


def parts(game=False):
    """Yield independent closed solids with straight sRGB corner colors."""
    for side in "RL":
        for piece, mat, mesh in _right(bool(game)):
            yield f"arms_{side}_{piece}", mat, mesh.copy() if side == "R" else a.mirror(mesh)


def weights(name, p):
    """Analytic smooth bind weights, also defined at arbitrary groom points."""
    _, side, part = name.split("_", 2)
    if part.removesuffix("_fibers") not in {"pelt", "mantle", "sweeps"}:
        return {"wrist" + side: 1.0}
    x, y, z = np.asarray(p).T
    x = abs(x)
    elbow_level = y + 0.19 * (z + 57) + 0.16 * (x - 524)
    wrist_level = y + 0.08 * (z + 359)
    top = a.smooth(512.0, 736.0, elbow_level)
    hand = 1 - a.smooth(191.0, 299.0, wrist_level)
    chest = (
        top * 0.90 * (1 - a.smooth(209.0, 386.0, x + 0.11 * (z + 170))) * a.smooth(788.0, 1040.0, y)
    )
    return {
        "chest": chest,
        "shoulder" + side: top - chest,
        "elbow" + side: (1 - top) * (1 - hand),
        "wrist" + side: (1 - top) * hand,
    }


def sockets(game=False):
    """Copies of the shared bind centres and the four knuckle contacts per side."""
    bind = bones()
    out = {
        k: bind[k][1].copy()
        for side in "RL"
        for k in ("shoulder" + side, "elbow" + side, "wrist" + side, "knuckle" + side)
    }
    for side, sign in [("R", 1), ("L", -1)]:
        for i, finger in enumerate(("index", "middle", "ring", "little")):
            p = _right(bool(game))[4 + 2 * i][2][:, :, :3].reshape(-1, 3)
            out[f"{finger}{side}_contact"] = p[p[:, 1].argmin()] * [sign, 1, 1]
    return out


def bounds(game=False):
    """Ungroomed bind-space AABB (min, max)."""
    pts = [mesh[:, :, :3].reshape(-1, 3) for _, _, mesh in parts(game)]
    return np.stack(
        (np.min([p.min(0) for p in pts], axis=0), np.max([p.max(0) for p in pts], axis=0))
    )
