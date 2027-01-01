"""Cairn torso: section-sculpted, material-split continuous thorax in rig cm."""

from functools import lru_cache

import numpy as np
import rig
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import bridge, grad, mix, rgb, ring, smooth, surface, unit

# Horizontal anatomical stations: y, breast, dorsum, scapular width coefficient,
# croup width coefficient. Width equals the coefficient times sin(azimuth).
_SECTIONS = np.array(
    [
        [390, 142, 142, 0, 0],
        [402, 32, 252, 132, 126],
        [430, -66, 357, 205, 183],
        [480, -164, 468, 265, 233],
        [550, -259, 558, 309, 279],
        [620, -322, 611, 347, 320],
        [690, -358, 632, 380, 349],
        [760, -383, 626, 398, 354],
        [835, -406, 604, 414, 330],
        [910, -428, 566, 430, 287],
        [970, -436, 493, 435, 235],
        [1025, -437, 349, 419, 173],
        [1075, -434, 126, 375, 117],
        [1125, -425, -63, 308, 96],
        [1170, -424, -128, 252, 91],
        [1210, -419, -162, 190, 82],
        [1238, -396, -207, 128, 71],
        [1260, -323, -323, 0, 0],
    ],
    dtype=float,
)
_Y0, _Y1 = _SECTIONS[[0, -1], 0]
_YSPAN = _Y1 - _Y0
_MIDZ = PchipInterpolator(_SECTIONS[:, 0], _SECTIONS[:, 1:3].mean(axis=1))
_sq = np.sqrt(np.maximum(0.0, 1 - (2 * (_SECTIONS[:, 0] - _Y0) / _YSPAN - 1) ** 2))
_scales = np.c_[(np.diff(_SECTIONS[:, 1:3], axis=1) * 0.5), _SECTIONS[:, 3:5]]
_scales[1:-1] /= _sq[1:-1, None]
_scales[[0, -1]] = _scales[[1, -2]]
_RADII = PchipInterpolator(_SECTIONS[:, 0], _scales)
_RNG = np.random.default_rng(rig.SEED)
_PHASE = _RNG.uniform(0, 2 * np.pi, 12)


def _bump(q, center, span):
    return np.exp(-(((q - center) / span) ** 2))


def sockets():
    """Copies of the root positions intended to overlap the adjacent models."""
    out = {k: rig.bones()[k][1].copy() for k in ("pelvis", "chest", "head")}
    out.update(
        {
            ("shoulder" if kind == "arm" else "hip") + side: p[0].copy()
            for side, kind, p in rig.chains()
        }
    )
    return out


def weights(name, p):
    """Spatial blend, identical for skin, fur, the seam, and shared groom."""
    x, y, z = np.asarray(p).T
    waist = z + 0.15 * (y - 745) + 0.055 * abs(x)
    pelvis = smooth(15, 378, waist)
    head = (
        (1 - pelvis)
        * 0.88
        * smooth(1087, 1255, y)
        * (1 - 0.28 * smooth(-290, -115, z))
        * (1 - 0.26 * smooth(120, 287, abs(x)))
    )
    return {"pelvis": pelvis, "chest": 1 - pelvis - head, "head": head}


def _sculpt(y, c, s, game):
    """Outer-surface geometry, signed bare-skin field, and both diffuse palettes."""
    a = np.arccos(np.clip(c, -1, 1))  # unsigned azimuth; 0 = breast
    h = np.sqrt(np.maximum(0.0, 1 - (2 * (y - _Y0) / _YSPAN - 1) ** 2))
    depth, scapula, croup = np.moveaxis(_RADII(y) * h[..., None], -1, 0)
    z = _MIDZ(y) - depth * c
    x = s * (scapula + (croup - scapula) * smooth(0.95, 2.19, a))
    u = abs(x)

    # Nape crest, paired scapular ridges, rib spring, and the croup divide.
    axial = 11 * _bump(x, 0, 83) * _bump(y, 1165, 114) * smooth(0.1, 1.55, a)
    scap = _bump(y, 1001, 144) * _bump(z, -140, 156) * _bump(a, 1.09, 0.48)
    haunch = _bump(z, 393, 192) * _bump(y, 763, 181) * _bump(a, 2.20, 0.52)
    x += np.sign(x) * (12 * scap + 10 * haunch) * np.minimum(1.0, u / 100)
    y = (
        y
        + (axial + 12 * scap - 12 * _bump(x, 0, 78) * _bump(z, 289, 230) * smooth(907, 1030, y)) * h
    )

    # The bare breast is a field on the same skin as the coat, not a shell on top.
    # It narrows under the throat and comes to a rounded point on the belly.
    width = 196 + 51 * smooth(648, 935, y)
    edge = 3.5 * np.sin(0.029 * y + 0.039 * x) + 2 * np.sin(0.058 * y - 0.081 * x)
    oval = 1 - (x / width) ** 2 - ((y - 840) / np.where(y > 840, 224, 269)) ** 2
    field = np.minimum(153 * oval + edge, (1.23 - a) * 185)

    # Paired pectoral spring with a steep lower insertion, sternum hollow,
    # costal arch and compressed belly folds. All are displacements, not decals.
    pheight = 885 + 0.115 * u + 0.0005 * (u - 133) ** 2
    lower = 783 - 0.22 * u + 0.00173 * u * u
    pec = _bump(u, 125, 89) * _bump(y, pheight, 120) * smooth(lower - 16, lower + 57, y)
    insertion = _bump(y, lower, 12 + 0.012 * u) * _bump(u, 115, 109)
    sternum = _bump(x, 0, 27) * _bump(y, 873, 94)
    abdominal = _bump(x, 0, 142) * _bump(y, 678, 125)
    costal = _bump(u, 142, 86) * _bump(y, 729 + 0.39 * u, 38)
    navel = _bump(x, -5, 16) * _bump(y, 652, 13)
    papilla = _bump(u, 150, 12) * _bump(y, 821 + 0.027 * x, 11)
    areola = _bump(u, 150, 24) * _bump(y, 821 + 0.027 * x, 20)
    crease = np.zeros_like(y)
    for i, (ctr, slope) in enumerate(((661, 0.10), (685, 0.22), (706, 0.25), (739, 0.16))):
        path = ctr + slope * u + 0.0016 * (u - 66) ** 2 + 5 * np.sin(x * 0.027 + i * 0.9)
        crease += _bump(y, path, 5.0 if game else 3.6) * _bump(u, 46 + i * 16, 65 + i * 11)
    anatomy = (
        59 * pec
        + 18 * abdominal
        + 15 * costal
        - 12 * insertion
        - 15 * sternum
        - 7 * navel
        + 4.4 * papilla
        - 3.0 * crease
    )
    front = 1 - smooth(0.48, 1.36, a)
    z -= anatomy * front

    # Combed relief. Features are periodic at the back seam; shorter frequencies
    # are omitted from Game to preserve a clean normal field on the sparse mesh.
    theta = np.arctan2(s, c)
    flow = theta + 0.23 * np.sin(theta) * np.sin((y - 831) * 0.006)
    flow += 0.066 * np.sin(0.015 * y + 3 * theta) + 0.037 * np.sin(7 * theta - y * 0.016)
    flow += 0.048 * np.sin(11 * theta + 0.012 * y) * np.sin(3 * theta + y * 0.015)
    a_lock = np.sin(19 * flow + y * 0.047 + _PHASE[0])
    b_lock = np.sin(29 * flow - y * 0.013 + _PHASE[1])
    c_lock = np.sin(13 * flow + y * 0.038 + _PHASE[2])
    broad = a_lock + 0.66 * b_lock + 0.39 * c_lock
    comb = 1.5 * a_lock + 0.72 * b_lock + 0.78 * c_lock + 0.58 * np.sin(42 * flow + 0.026 * y)
    comb *= 0.81 + 0.48 * smooth(837, 1209, y) + 0.12 * np.sin(6 * theta + y * 0.017)
    if not game:
        comb += 0.74 * np.sin(68 * flow + 0.046 * y) + 0.42 * np.sin(83 * flow - 0.034 * y)
    hide_noise = 0.78 * np.sin(0.146 * x + 0.177 * y) * np.sin(
        0.173 * y - 0.132 * x
    ) + 0.55 * np.sin(0.237 * x - 0.102 * y + _PHASE[4])
    bare = smooth(-22, 12, field)
    local = smooth(0.02, 0.28, h)
    neck = 0.73 + 0.35 * smooth(905, 1125, y)
    relief = comb * (1 - bare) * local * neck
    z += -c * relief - hide_noise * bare * (0.8 if game else 1.38)
    x += s * relief
    y += (
        (2.4 * np.sin(17 * theta + 0.027 * y) + 1.2 * np.sin(29 * theta - 0.031 * y))
        * (1 - bare)
        * h
    )

    # A ragged silver mantle follows the high ribs and rolls over the croup.
    # The copper trap strokes wrap laterally up the nape, leaving a charcoal crest.
    rip = 7.6 * broad + 6 * np.sin(0.013 * x + 0.022 * z + _PHASE[3])
    silver_edge = 888 - 61 * _bump(z, 193, 184) + 34 * smooth(411, 605, z) - 16 * _bump(x, 0, 138)
    ash = (
        smooth(4, 139, z + rip * 1.5)
        * smooth(-53, 56, y - silver_edge + rip)
        * (1 - 0.69 * smooth(460, 651, z - rip))
    )
    saddle_top = smooth(0, 120, y - silver_edge + 20 + rip)
    ash_tone = mix(rgb("65718a"), rgb("929eb3"), saddle_top)
    mantle = (
        smooth(769, 1027, y + rip * 0.85)
        * (1 - smooth(-46, 123, z - rip * 2))
        * smooth(61, 181, u + rip * 0.9)
        * (1 - 0.91 * smooth(1157, 1254, y))
    )
    mantle *= 0.50 + 0.50 * smooth(-0.44, 1.07, broad + 0.3 * np.sin(0.024 * y + 3 * a))
    mantle *= 0.70 + 0.30 * smooth(0.31, 0.78, a)
    pelt_t = np.clip(0.53 + 0.19 * broad + 0.13 * smooth(600, 1180, y), 0, 1)
    fur = grad(pelt_t, 0.0, "191b23", 0.53, "272934", 1.0, "404351")
    fur = mix(fur, ash_tone * (1 + 0.096 * broad[..., None]), ash)
    copper_t = np.clip(0.61 + 0.21 * broad + 0.13 * np.sin(0.021 * y - 0.05 * z), 0, 1)
    copper = grad(copper_t, 0.0, "583027", 0.67, "9c5135", 1.0, "bd7050")
    fur = mix(fur, copper, mantle)
    fur = mix(fur, rgb("211b1b"), 0.24 * smooth(-51, 0, field) * front)
    wrinkles = np.clip(
        0.33 * insertion + 0.29 * sternum + 0.30 * crease + 0.44 * navel + 0.32 * areola, 0, 0.85
    )
    skin = mix(rgb("453a36"), rgb("241e1f"), wrinkles)
    skin *= 1 + (0.095 * hide_noise + 0.12 * pec - 0.10 * papilla)[..., None]
    skin = mix(fur * 0.72, skin, smooth(-5, 33, field))
    return np.stack((x, y, z), axis=-1), field, np.clip(fur, 0, 1), np.clip(skin, 0, 1)


def _exterior(game):
    ny, nt = (50, 74) if game else (122, 160)
    lat = np.linspace(0, np.pi, ny + 2)[1:-1]
    y = np.broadcast_to((_Y0 + 0.5 * _YSPAN * (1 - np.cos(lat)))[:, None], (ny, nt))
    c, s = np.broadcast_to(ring(nt), (ny, nt, 2)).transpose(2, 0, 1)
    p, field, fur, skin = (
        a.reshape(-1, 3) if a.ndim == 3 else a.ravel() for a in _sculpt(y, c, s, game)
    )
    v = np.vstack((p, [0, _Y0, _MIDZ(_Y0)], [0, _Y1, _MIDZ(_Y1)]))
    f = [j for i in range(ny - 1) for j in bridge(i * nt, (i + 1) * nt, nt)]
    for j in range(nt):
        k = (j + 1) % nt
        f.extend([(ny * nt, k, j), (ny * nt + 1, (ny - 1) * nt + j, (ny - 1) * nt + k)])
    field = np.r_[field, -100, -100]
    # Snap samples close to the interface onto the boundary to avoid sliver faces.
    field[abs(field) < (0.65 if game else 0.31)] = 0
    fur = np.vstack((fur, rgb("191b23"), rgb("292c37")))
    skin = np.vstack((skin, rgb("241e1f"), rgb("241e1f")))
    return v, np.asarray(f)[:, ::-1], field, fur, skin


def _split(game):
    """Cut the closed outer surface once; share a deeply inset closure."""
    v, f, field, fur, skin = _exterior(game)
    # Obtain exterior normals from the full welded mesh, including its original
    # seam topology. Keep them on both sides of the cut, independently of the cap.
    ext = surface(v, f, fur)
    vn = np.empty_like(v)
    vn[f.ravel()] = ext[:, :, 3:6].reshape(-1, 3)
    V, N, FUR, SKIN = [list(a) for a in (v, vn, fur, skin)]
    cut = {}
    boundary = set()
    outside, inside = [], []

    def crossing(i, j):
        if field[i] == 0:
            return i
        if field[j] == 0:
            return j
        i, j = min(i, j), max(i, j)
        key = (i, j)
        if key not in cut:
            t = field[i] / (field[i] - field[j])
            cut[key] = len(V)
            V.append(mix(v[i], v[j], t))
            N.append(unit(mix(vn[i], vn[j], t)))
            FUR.append(mix(fur[i], fur[j], t))
            SKIN.append(mix(skin[i], skin[j], t))
        return cut[key]

    for tri in f:
        if field[tri].min() >= 0 and field[tri].max() > 0:
            inside.append(tuple(tri))
            boundary.update(int(i) for i in tri if field[i] == 0)
        elif field[tri].max() <= 0:
            outside.append(tuple(tri))
        else:
            for side, dst in ((1, inside), (-1, outside)):
                poly = []
                for i, j in zip(np.roll(tri, 1), tri):
                    a, b = field[[i, j]] * side
                    if a * b < 0:
                        k = crossing(i, j)
                        poly.append(k)
                        boundary.add(k)
                    if b >= 0:
                        poly.append(j)
                        if b == 0:
                            boundary.add(int(j))
                if len(poly) >= 3:
                    dst.extend((poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1))

    # Directed open edge cycle of the hide. Geometric seam is welded even though
    # the buried closure deliberately uses a separate hard normal at its edge.
    ef = np.asarray(inside)
    edges = np.stack((ef, np.roll(ef, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, inv, cnt = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    edges = edges[cnt[inv] == 1]
    step = dict(edges)
    assert len(step) == len(edges) and set(step) <= boundary
    walk = [int(edges[0, 0])]
    while step[walk[-1]] != walk[0]:
        walk.append(int(step[walk[-1]]))
        assert len(walk) <= len(edges)
    assert len(walk) == len(edges)
    V, N, FUR, SKIN = map(np.asarray, (V, N, FUR, SKIN))

    rim = V[walk]
    inner = np.array([0.0, 815.0, -99.0])
    # A single conical pocket with near-vertical skirt and recessed sloping
    # walls avoids a horizontal broad fur-covered plate right under the chest.
    bands = [
        rim,
        rim + [0, 0, 75],
        mix(rim, inner, 0.42) + [0, 0, 67],
        mix(rim, inner, 0.73) + [0, 0, 37],
    ]
    m = len(walk)
    capV = np.vstack((*bands, inner))
    capF = np.asarray(
        [j for i in range(len(bands) - 1) for j in bridge(i * m, (i + 1) * m, m)]
        + [
            ((len(bands) - 1) * m + i, (len(bands) - 1) * m + (i + 1) % m, len(bands) * m)
            for i in range(m)
        ]
    )[:, ::-1]
    front = surface(V, np.asarray(inside), SKIN, N)
    pelt = surface(V, np.asarray(outside), FUR, N)
    hide_cap = surface(capV, capF, "241e1f")
    fur_cap = surface(capV, capF[:, ::-1], "211c20")
    return (
        ("torso_pelt", "fur", np.concatenate((pelt, fur_cap))),
        ("torso_breast", "skin", np.concatenate((front, hide_cap))),
    )


@lru_cache(maxsize=2)
def _baked(game):
    return _split(game)


def parts(game=False):
    """Unskinned BlockN corner soup (XYZ, outward unit norm, sRGB)."""
    for name, material, T in _baked(bool(game)):
        yield name, material, T.copy()


def bounds(game=False):
    """LOD geometry extent, excluding automatically grown coat fibers."""
    v = np.vstack([T[:, :, :3].reshape(-1, 3) for _, _, T in _baked(bool(game))])
    return np.stack((v.min(0), v.max(0)))
