"""Cairn hindquarters. Authored in bind-space cm, +Y up and -Z forward."""

from functools import lru_cache

import numpy as np
import rig
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import grad, mirror, mix, rgb, ring, shell, smooth, surface, unit

# y, lateral center, z center, lateral radius, fore radius, rear radius.
# Unequal front/back widths put the meat behind the patella and lower on the calf.
PROFILE = np.array(
    [
        (62, 246, 429, 51, 37, 45),
        (79, 247, 428, 77, 59, 64),
        (108, 246, 426, 80, 69, 71),
        (143, 246, 410, 77, 72, 73),
        (178, 246, 385, 84, 75, 83),
        (230, 247, 339, 101, 87, 103),
        (283, 253, 277, 111, 95, 113),
        (332, 259, 219, 107, 89, 107),
        (372, 264, 157, 102, 80, 105),
        (402, 265, 142, 108, 84, 112),
        (434, 257, 150, 109, 84, 119),
        (470, 245, 177, 114, 84, 137),
        (513, 225, 218, 131, 93, 150),
        (564, 207, 260, 150, 109, 160),
        (616, 190, 304, 163, 129, 167),
        (666, 184, 350, 164, 140, 160),
        (708, 179, 367, 156, 143, 139),
        (749, 172, 373, 134, 126, 120),
        (787, 167, 371, 96, 90, 88),
        (817, 162, 364, 48, 51, 45),
        (827, 161, 361, 16, 16, 15),
    ],
    float,
)


def pelt(game, side):
    y = np.linspace(PROFILE[0, 0], PROFILE[-1, 0], 28 if game else 65)[:, None]
    cx, cz, w, front, rear = PchipInterpolator(PROFILE[:, 0], PROFILE[:, 1:])(y).transpose(2, 0, 1)
    n = 36 if game else 66
    cs, sn = ring(n).T
    a = np.arange(n) * (2 * np.pi / n)
    ca = np.cos
    damp = smooth(63, 103, y) * (1 - smooth(765, 826, y))
    # Sculpted fascia over a continuous haunch; long strands belong to coat.dress.
    outer_hip = 0.045 * smooth(450, 655, y) * ca(2 * a + 0.8)
    calf_twist = 0.047 * np.exp(-(((y - 268) / 103) ** 2)) * ca(3 * a - y / 94)
    hock_run = 0.029 * ca(7 * a + 0.016 * y + 0.6 * ca(3 * a - y / 174))
    detail = 0.013 * ca(14 * a + 0.021 * y) + 0.007 * ca(22 * a - 0.033 * y)
    d = 1 + damp * (outer_hip + calf_twist + hock_run + detail * (0.52 if game else 1))
    x = cx + w * cs * d
    z = cz - (rear + (front - rear) * smooth(-0.29, 0.29, sn)) * (sn * d)
    # An uneven low hem, sunk into the skin cuff. These are not separate hairs.
    hem = 1 - smooth(63, 154, y)
    reach = 3.3 * ca(4 * a - 0.2) + 6.9 * ca(7 * a + 0.4) + 3.8 * ca(15 * a - 1)
    yy = y + hem * reach
    x += hem * cs * (2.0 * ca(9 * a + 0.8) + 1.4 * ca(17 * a))
    z -= hem * sn * (2.3 * ca(9 * a + 0.8) + 1.6 * ca(17 * a))
    pts = np.stack((x, yy + np.zeros_like(x), z), axis=-1)
    phase = np.random.default_rng(rig.SEED + (0 if side == "R" else 1)).uniform(0, 2 * np.pi, 3)
    lane = a + 0.12 * ca(y / 92 + 2 * a) + 0.05 * ca(6 * a - y / 41)
    mottled = (
        0.450
        + 0.101 * ca(5 * lane - y / 61 + phase[0])
        + 0.060 * ca(13 * lane + y / 72 + phase[1])
        + 0.080 * ca(3 * lane + y / 125)
        + 0.10 * cs
        + 0.062 * ca(21 * lane - y / 51 + phase[2])
    )
    c = grad(mottled, 0, "191b23", 0.47, "272934", 0.89, "404351")
    # Ash is strongest posterolaterally; feather the silver greys into the flank.
    tide = y + 49 * cs - 60 * sn + 14 * ca(3 * lane - y / 96) + 7 * ca(12 * lane)
    ash = smooth(680, 827, tide) * (0.60 + 0.31 * smooth(-0.89, -0.24, cs))
    frost = grad(mottled, 0, "525d6e", 0.47, "7b879c", 1, "a4b0c5")
    c = mix(c, frost, ash)
    return shell(pts, c)


# Digits in medial-to-lateral order. Origins and tips are in the XZ plane, followed
# by half-width, central height and vertical thickness. The hallux has its own
# nearly lateral axis, while the four long toes fan gently around it.
DIGITS = (
    ((185, 349), (98, 251), 29, 42, 33),
    ((194, 323), (157, 177), 28, 40, 34),
    ((232, 315), (215, 160), 27, 39, 33),
    ((269, 324), (274, 176), 26, 36, 32),
    ((298, 340), (329, 204), 24, 33, 30),
)
BASES = (
    # position, axis-aligned radii, norm exponent
    ((240, 33, 461), (88, 44, 75), 2.28),  # broad, callused heel
    ((246, 56, 421), (83, 65, 94), 2.10),  # cuff hidden in ankle pelt
    ((237, 30, 348), (100, 43, 106), 2.35),  # muscular transverse forefoot
    ((199, 31, 362), (63, 44, 70), 2.18),  # medial eminence
    ((291, 27, 344), (49, 40, 88), 2.46),  # lateral pad
)


def digit_frame(i):
    root, tip, w, h, r = DIGITS[i]
    axis = unit(np.subtract(tip, root))
    return (
        np.array(root),
        axis,
        np.array([-axis[1], axis[0]]),
        np.linalg.norm(np.subtract(tip, root)),
        w,
        h,
        r,
    )


def toe_shape(t, w, h, r):
    center = h + 2.1 * np.exp(-(((t - 0.32) / 0.23) ** 2)) - 15 * t**2
    width = w * (1.05 - 0.12 * t + 0.055 * np.exp(-(((t - 0.75) / 0.16) ** 2)))
    height = r * (1 - 0.23 * t)
    return center, width, height


def toe_fold(i, t, lat, upper, game):
    grooves = np.zeros_like(t)
    folds = ((0.43, 0.024, 2.1), (0.568, 0.030, 4.2), (0.717, 0.023, 3.7))
    for j, (along, width, depth) in enumerate(folds):
        if game and j == 0:
            continue
        ridge = along + 0.009 * np.sin(i * 0.9 + j * 0.9) + (0.041 - j * 0.009) * lat**2
        ridge += 0.020 * lat * np.sin(i + j * 0.9) + 0.005 * np.sin(lat * 5 + i + j)
        grooves += depth * np.exp(-(((t - ridge) / (width * (1.31 if game else 1))) ** 2))
    return grooves * upper * np.exp(-0.44 * lat**4)


def toe_field(p, i, game):
    o, a, s, length, w, h, r = digit_frame(i)
    q = p[:, [0, 2]] - o
    t = q @ a / length
    u = q @ s
    center, width, height = toe_shape(np.clip(t, -0.5, 1.35), w, h, r)
    v = (p[:, 1] - center) / height
    lat = u / width
    n = 2.46
    d = ((abs((t - 0.455) / 0.552) ** n + abs(lat) ** n + abs(v) ** n) ** (1 / n) - 1) * w
    fold = toe_fold(i, t, lat, smooth(-0.16, 0.60, v), game)
    return d + fold, fold


def smin(a, b, k):
    h = np.maximum(k - abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * (0.25 * k)


def skin_field(p, game, finish=False):
    fields = []
    x, y, z = p.T
    for c, a, n in BASES:
        q = np.abs((p - c) / a)
        fields.append(((q**n).sum(1) ** (1 / n) - 1) * min(a))
    d = fields[0]
    for other in fields[1:]:
        d = smin(d, other, 10.0)
    toe_occlusion = np.zeros_like(d)
    for i in range(5):
        toe, turn = toe_field(p, i, game)
        # Tighter join ahead of the web, leaving recognisable clefts at the ends.
        blend = (3.2 + 11.5 * smooth(226, 329, z)) if i != 0 else (3.5 + 8.5 * smooth(258, 316, z))
        d = smin(d, toe, blend)
        toe_occlusion = np.maximum(toe_occlusion, turn * (1 - smooth(1, 12, abs(toe))))
    # Callus folds of the inner heel and creased upper forefoot; carved, not inked.
    rear = smooth(418, 470, z) * smooth(1, 17, y) * (1 - smooth(59, 97, y))
    k = y + 0.090 * (z - 464) + 4 * np.cos((x - 233) / 29)
    crease = np.zeros_like(d)
    for j in (14, 26, 40, 54) if not game else (16, 36, 54):
        crease += 1.15 * np.exp(-(((k - j) / (2.15 if game else 1.75)) ** 2)) * rear
    saddle = smooth(48, 72, y) * (1 - smooth(348, 398, z)) * smooth(243, 272, z)
    k = z - 0.0028 * (x - 246) ** 2 + 4 * np.sin((x - 214) / 28)
    for j in (286, 303, 325):
        crease += 1.22 * np.exp(-(((k - j) / (3.3 if game else 2.35)) ** 2)) * saddle
    pebble = 0.085 * np.sin(0.67 * x + 0.51 * y) * np.sin(0.65 * z - 0.39 * y) if not game else 0.0
    tendons = np.zeros_like(d)
    for i, line in enumerate((181.0, 226.0, 270.0, 302.0)):
        side = x - line - 0.065 * (z - 323) * (1.5 - i)
        tendons += np.exp(-((side / 11) ** 2)) * (1 + 0.16 * np.cos(z / 20 + i))
    d += crease + pebble * smooth(1, 19, y) - 1.9 * tendons * saddle
    d = np.maximum(d, -y)
    if not finish:
        return d
    fleck = (
        0.46
        + 0.043 * np.sin(0.123 * x + 0.148 * y) * np.cos(0.095 * z - 0.062 * x)
        + 0.044 * np.cos(0.048 * z + 0.051 * x - 0.092 * y)
        + 0.028 * np.sin(0.36 * y - 0.33 * x + 0.25 * z)
        + 0.022 * np.sin(0.76 * x - 0.36 * z) * np.cos(0.53 * y + 0.12 * z)
    )
    fleck += 0.075 * smooth(12, 38, y) * (1 - smooth(315, 431, z))
    fleck -= 0.076 * toe_occlusion + 0.062 * crease
    fleck -= 0.16 * (1 - smooth(0, 21, y))
    c = grad(fleck, 0, "241e1f", 0.31, "372d2a", 0.53, "4d4139", 0.86, "685b4f")
    cuff = smooth(345, 396, z) * smooth(45, 101, y)
    return mix(c, rgb("2c292c"), cuff * 0.57)


# One surface-net vertex per crossing cell, with a quad around each crossing
# lattice edge. This retains the sharp web slots without tetrahedral slivers.
_CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
)


def polygonize(game):
    step = np.array((15.660494, 10.232453, 15.303017) if game else (8.068484, 5.888466, 8.128818))
    lo = np.array(
        (61.459796, -10.864840, 138.489492) if game else (61.723378, -9.440261, 138.921273)
    )
    hi = np.array((379.0, 132.0, 552.0))
    ijk = np.indices(np.ceil((hi - lo) / step).astype(int) + 1)
    shape = np.array(ijk.shape[1:])
    gx = ijk.reshape(3, -1).T * step + lo
    d = skin_field(gx, game).reshape(shape)
    idx = np.arange(len(gx)).reshape(shape)
    cube = np.column_stack(
        [
            idx[i : shape[0] - 1 + i, j : shape[1] - 1 + j, k : shape[2] - 1 + k].ravel()
            for i, j, k in _CORNERS
        ]
    )
    signed = d.ravel()[cube] < 0
    active = signed.any(1) & ~signed.all(1)
    cube, signed = cube[active], signed[active]
    vertex_index = np.full(active.size, -1)
    vertex_index[active] = np.arange(len(cube))
    vertex_index = vertex_index.reshape(shape - 1)
    v = np.zeros((len(cube), 3))
    count = np.zeros(len(v))
    for a in range(8):
        for bit in (1, 2, 4):
            b = a ^ bit
            if b <= a:
                continue
            cross = signed[:, a] != signed[:, b]
            aa, bb = cube[cross][:, [a, b]].T
            da, db = d.ravel()[[aa, bb]]
            v[cross] += mix(gx[aa], gx[bb], da / (da - db))
            count[cross] += 1
    v /= count[:, None]
    v[np.abs(v[:, 1]) < 1.0e-9, 1] = 0.0
    # Field normals are independent of the diagonals selected for the quads.
    offset = np.eye(3) * (4.2 if game else 2.3)
    normals = unit(
        np.column_stack([skin_field(v + e, game) - skin_field(v - e, game) for e in offset])
    )
    faces = []
    eye = np.eye(3, dtype=int)
    for axis in range(3):
        axis0, axis1 = np.moveaxis(d, axis, 0)[:-1], np.moveaxis(d, axis, 0)[1:]
        coords = np.column_stack(np.where(np.moveaxis((axis0 < 0) != (axis1 < 0), 0, axis)))
        s, t = eye[(axis + 1) % 3], eye[(axis + 2) % 3]
        offsets = np.array([-s - t, -t, s * 0, -s])
        corners = coords[:, None] + offsets
        assert ((corners >= 0) & (corners < shape - 1)).all(), "foot exceeds lattice"
        quad = vertex_index[tuple(corners.transpose(2, 0, 1))]
        rev = d[tuple(coords.T)] > 0
        quad[rev] = quad[rev, ::-1]
        assert quad.min() >= 0

        # Split along the diagonal that best preserves the smooth surface.
        def triangulate(a, b, c, e):
            q = quad[:, [[a, b, c], [a, c, e]]]
            p = v[q]
            n = unit(np.cross(p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0]))
            dot = np.einsum("tvc,tvc->tv", n, normals[q].mean(2)).min(1)
            return q, dot

        q02, score02 = triangulate(0, 1, 2, 3)
        q13, score13 = triangulate(1, 2, 3, 0)
        use13 = score13 > score02
        q02[use13] = q13[use13]
        faces.append(q02.reshape(-1, 3))
    f = np.concatenate(faces)
    data = surface(v, f, skin_field(v, game, finish=True), normals)
    p = v[f]
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    bad = np.einsum("ij,ij->i", n, data[:, :, 3:6].mean(1)) < 0.11
    data[bad, :, 3:6] = n[bad, None]
    return data


def dorsum(xz, skin):
    """Orthographic hit against the actual LOD to seat the nail plate."""
    p = skin[:, :, :3]
    b, c = p[:, 1:, :][:, :, [0, 2]].transpose(1, 0, 2) - p[:, 0, [0, 2]]
    den = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    # Upper faces only: N_y and the projected 2D determinant have opposite signs.
    keep = den < -1e-8
    p, b, c, den = p[keep], b[keep], c[keep], den[keep]
    dv = xz[:, None, :] - p[:, 0, [0, 2]]
    u = (dv[:, :, 0] * c[:, 1] - dv[:, :, 1] * c[:, 0]) / den
    v = (b[:, 0] * dv[:, :, 1] - b[:, 1] * dv[:, :, 0]) / den
    y = p[:, 0, 1] * (1 - u - v) + p[:, 1, 1] * u + p[:, 2, 1] * v
    y[(u < 0) | (v < 0) | (u + v > 1)] = -np.inf
    hits = y.max(1)
    assert np.isfinite(hits).all(), "nail leaves the toe cap"
    return hits


def nail(i, game, skin):
    o, a, s, length, w, h, r = digit_frame(i)
    cs, sn = ring(16 if game else 28).T
    cs, sn = [np.sign(q) * abs(q) ** 0.75 for q in (cs, sn)]
    rings, colors = [], []
    profile = (
        (0.69, -3.3),
        (0.99, -1.50),
        (1.0, 0.45),
        (0.91, 1.45),
        (0.66, 2.35),
        (0.35, 2.75),
        (0.088, 2.80),
    )
    if game:
        profile = (profile[0], profile[1], profile[3], profile[4], profile[-1])
    nail_center = (0.834 if i == 4 else 0.850) if game else 0.863
    nail_length = 0.087 if game else 0.096
    for scale, elev in profile:
        lat = scale * cs * (0.59 - 0.048 * sn) + 0.025 * (-1) ** i
        if game and i == 4:
            lat = 0.88 * lat - 0.028
        t = nail_center + scale * sn * nail_length + 0.009 * cs * scale
        _, width, _ = toe_shape(t, w, h, r)
        xyz = o + np.outer(t * length, a) + np.outer(lat * width, s)
        yy = dorsum(xyz, skin) + elev + 0.17 * np.cos(14 * lat)
        rings.append(np.column_stack([xyz[:, 0], yy, xyz[:, 1]]))
        tone = 0.50 + 0.13 * sn * scale - 0.10 * abs(cs * scale) + 0.025 * np.sin(29 * lat + i)
        tone += 0.07 * (1 - scale)
        colors.append(grad(tone, 0, "39312e", 0.34, "534a44", 0.62, "757067", 0.95, "a39b8c"))
    return shell(rings, colors)


@lru_cache(maxsize=2)
def _foot(game):
    skin = polygonize(game)
    return skin, tuple(nail(i, game, skin) for i in range(5))


@lru_cache(maxsize=4)
def _pelt(game, side):
    return pelt(game, side)


def parts(game=False):
    """Triangle soup per closed pelt, connected foot, and individual nail plate."""
    skin, nails = _foot(game)
    for side, convert in (("R", np.copy), ("L", mirror)):
        yield f"legs_{side}_pelt", "fur", convert(_pelt(game, side))
        yield f"legs_{side}_foot", "skin", convert(skin)
        for i, mesh in enumerate(nails, 1):
            yield f"legs_{side}_nail_{i}", "nail", convert(mesh)


def weights(name, p):
    p = np.asarray(p)
    _, side, part, *_ = name.split("_")
    if part != "pelt":
        return {"ankle" + side: 1.0}
    x, y, z = p.T
    hip = smooth(310, 468, y)
    ankle = 1 - smooth(115, 225, y)
    pelvis = hip * smooth(683, 804, y - 0.21 * (abs(x) - 181) + 0.05 * (z - 348))
    return {
        "pelvis": pelvis,
        "hip" + side: hip - pelvis,
        "knee" + side: 1 - hip - ankle,
        "ankle" + side: ankle,
    }


def sockets():
    """Absolute live rig landmarks (not invented bones), returned as copies."""
    return {
        k: p.copy()
        for k, (_, p) in rig.bones().items()
        if k.startswith(("hip", "knee", "ankle", "sole"))
    }


def bounds(game=False):
    p = np.concatenate([t[:, :, :3].reshape(-1, 3) for _, _, t in parts(game)])
    return np.stack([p.min(0), p.max(0)])
