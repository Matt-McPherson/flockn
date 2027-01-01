"""Rest-space spot pattern, UV charts with padding, pore and leather maps."""

from functools import lru_cache

import dog
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from flockn.anatomy import mix, smooth, unit
from flockn.retopo import png
from flockn.transfer import uv_samples


@lru_cache(None)
def field(seed):
    return np.random.default_rng(dog.SEED + seed).standard_normal((91, 91, 91)).astype("f")


def pigment(p):
    x, u, v = dog.uv(p)
    ax = abs(x)
    side = np.sign(x)

    def noise(d, k=0):
        return 1.84 * map_coordinates(field(k), p.T / d, mode="grid-wrap", order=1)

    mottled = noise(6.5)
    blot = noise(2.8, 1)
    dapple = noise(1.26)
    fine = noise(0.53, 1)
    cloud = mottled * 2.1 + blot * 1.27 + dapple * 0.52 + fine * 0.33
    # Narrow blaze from the throat to sternum, taper into the belly.
    width = np.interp(v, [121, 143, 194, 221, 255, 266, 285], [5, 9, 16, 22, 26, 23, 0])
    bib = np.minimum(width - ax, np.minimum(134 - u + 0.26 * (v - 134), v - 125))
    underside = np.interp(
        u, [120, 164, 204, 245, 278, 318, 343, 365], [254, 251, 251, 244, 231, 227, 241, 253]
    )
    belly = np.minimum.reduce([v - underside, 32.0 - ax, u - 130.0, 347.0 - u])
    # Do not let white pass through the leg on the far side or run up the spine.
    belly = np.minimum(belly, np.maximum(280.0 - v, np.minimum(u - 187, 303 - u)))
    a = u - 150 + side * 0.94
    b = v - 191 + side * 1.2
    delta = np.hypot((a + b) * 0.73, (a - b) * 0.27)
    shoulder = np.minimum(10.6 - delta, ax - 30)
    shoulder = np.maximum(shoulder, np.minimum(12.0 - np.hypot(u - 144, v - 204), ax - 38))
    rump = np.minimum(21.0 - np.hypot(u - 378 + side * 2, (v - 218) * 0.78), ax - 36.0)
    rump = np.maximum(rump, np.minimum(13.0 - np.hypot(u - 389, v - 214), ax - 32.0))
    fade = smooth(133, 148, v) * smooth(405, 398, v)
    mark = np.maximum.reduce([bib, belly, shoulder, rump]) + 0.93 * cloud
    freckle = noise(1.93, 2) * 0.45 + blot * 0.47 + dapple * 0.34
    spots = smooth(-1.15, 0.86, mark)
    spots += smooth(1.58, 2.3, freckle) * (0.6 - spots * 0.98)
    spots += smooth(1.76, 2.6, -dapple) * (0.41 - 0.96 * spots)
    # Solid pigment maps multiply the artist's vertex tint relative to SKIN.
    cool = np.array([0.487, 0.397, 0.383])
    rose = np.array([0.92, 0.703, 0.64])
    skin = mix(cool, rose, np.clip(spots, 0, 1))
    shade = (
        1
        + 0.02 * noise(23.0)
        + 0.017 * mottled
        + 0.017 * blot
        + 0.019 * dapple
        + 0.028 * fine
        - 0.044 * smooth(1.4, 2.5, -freckle)
    )
    base = mix(dog.SKIN, dog.PINK, smooth(390, 405, v))
    return np.clip(mix(base, skin * shade[:, None], fade), 0, 1)


def charts(m):
    normals = m.face_normals
    axis = abs(normals).argmax(1)
    key = axis + 3 * (normals[np.arange(len(axis)), axis] < 0)
    pairs = m.face_adjacency
    pairs = pairs[key[pairs[:, 0]] == key[pairs[:, 1]]]
    g = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(key), len(key)))
    n, lab = connected_components(g, directed=False)
    order = np.argsort(lab, kind="stable")
    bounds = np.r_[0, np.bincount(lab).cumsum()]
    islands = []
    for i in range(n):
        group = order[bounds[i] : bounds[i + 1]]
        a = axis[group[0]]
        sign = 1 if key[group[0]] < 3 else -1
        ids, f = np.unique(m.faces[group], return_inverse=True)
        f = f.reshape(-1, 3)
        axes = [(a + 1) % 3, (a + 2) % 3]
        v = m.vertices.view(np.ndarray)[ids][:, axes]
        ext = np.ptp(v, axis=0)
        if ext[0] > ext[1]:
            v = v[:, ::-1]
            ext = ext[::-1]
            axes = axes[::-1]
            sign = -sign
        islands.append((ids, f, axes[0], sign, v - v.min(0), ext))
    return sorted(islands, key=lambda z: -z[-1][1])


def place(islands, res, pad):
    scale = res / np.sqrt(sum(np.prod(i[-1]) for i in islands)) * 1.03
    for _ in range(45):
        height = np.zeros(res, int)
        rects = []
        for *_, ext in islands:
            w, h = np.ceil(ext * scale).astype(int) + 2 * pad + 1
            if w > res:
                break
            row = np.lib.stride_tricks.sliding_window_view(height, w).max(1)
            x = row.argmin()
            y = row[x]
            if y + h > res:
                break
            height[x : x + w] = y + h
            rects.append((x, y, w, h))
        else:
            return scale, rects
        scale *= 0.955
    raise ValueError("cannot pack")


def relief(h):
    dx, dy = (np.roll(h, 1, i) - np.roll(h, -1, i) for i in (1, 0))
    return np.rint(127.5 + 127.5 * unit(np.dstack([dx, dy, np.full_like(h, 4.0)]))).astype("u1")


def facial(p):
    # Skin pigmentation in the rest frame: the muzzle pads have tiny dark
    # follicle openings but no whiskers. The neck lightens towards the bib.
    x, u, v = dog.uv(p)
    ax = abs(x)

    def noise(d, k=0):
        return 1.84 * map_coordinates(field(k), p.T / d, mode="grid-wrap", order=1)

    fine = noise(0.31)
    flecks = noise(0.93, 1)
    cloud = noise(3.4, 2)
    shadow = 1.0 - 0.06 * np.exp(-(((u - 37) / 21) ** 2) - ((v - 104) / 12) ** 2)
    value = (0.94 + 0.023 * fine + 0.015 * flecks + 0.012 * cloud) * shadow
    r = np.hypot((u - 71) * 0.83, v - 78)
    crease = smooth(11, 14, r) * smooth(25, 17, r) * smooth(17, 23, ax) * smooth(77, 85, v)
    fold = np.sin(3.5 * r + 0.36 * cloud + 0.12 * flecks) * crease
    value += 0.019 * fold
    blush = smooth(111, 129, v) * smooth(13, 2, ax) * smooth(100, 90, u) * 0.52
    value = value[:, None] * np.array([1.0, 1.0, 1.0]) + blush[:, None] * np.array(
        [0.11, 0.018, -0.022]
    )
    fade = smooth(131, 119, v)
    return np.clip(mix(np.full_like(value, 0.943), value, fade), 0, 1), fade * (
        0.68 * fine + 0.5 * flecks + 0.52 * fold
    )


def bake(m, game, head=False):
    res = 1024 if game else 2048
    pad = 5 if game else 9
    if head:
        res //= 2
    islands = charts(m)
    factor, rects = place(islands, res, pad)
    print("Pigment charts", len(islands), "density %.2f px/mm" % factor, flush=True)
    # Sample each island in its own rectangle; dilate after all samples are known.
    pts = []
    ij = []
    geo = []
    owner = np.zeros((res, res), np.int32)
    p = m.vertices.view(np.ndarray)
    for code, ((ids, f, ax, sgn, v, ext), (x, y, w, h)) in enumerate(zip(islands, rects), 1):
        uv = v * factor + [pad, pad]
        owner[y : y + h, x : x + w] = code
        for chunk in np.array_split(f, (len(f) + 699) // 700):
            xy, tri, weights = uv_samples(uv / [w - 1, h - 1], chunk, w, h)
            if len(xy):
                ij.append(xy + [x, y])
                pts.append(np.einsum("ij,ijk->ik", weights, p[ids[tri]]))
        ij.append(np.rint(uv).astype(int) + [x, y])
        pts.append(p[ids])
        geo.append((ids, f, ax, sgn, (uv + [x + 0.5, y + 0.5]) / res))
    coords = np.vstack(ij)
    xyz = np.vstack(pts)
    atlas = np.zeros((res, res, 3), np.uint8)
    height = np.zeros((res, res), np.float32)
    for sl in np.array_split(np.arange(len(coords)), 1 + len(coords) // 155000):
        x, y = coords[sl].T
        if head:
            rgb, height[y, x] = facial(xyz[sl])
        else:
            rgb = pigment(xyz[sl])
        atlas[y, x] = np.rint(rgb * 255).astype("u1")
    for x, y, w, h in rects:
        tile = atlas[y : y + h, x : x + w]
        mask = tile[:, :, 0] == 0
        assert not mask.all()
        nearest = tuple(distance_transform_edt(mask, return_distances=False, return_indices=True))
        tile[:] = tile[nearest]
        z = height[y : y + h, x : x + w]
        z[:] = z[nearest]
    atlas[owner == 0] = 240 if head else np.rint(dog.SKIN * 255).astype("u1")
    rng = np.random.default_rng(dog.SEED)
    h = rng.standard_normal((res, res), dtype=np.float32)
    details = 0.6 * h + gaussian_filter(h, 1.1) * 1.7
    if head:
        details = height + 0.25 * h
    image = Image.fromarray(atlas)
    return geo, (png(image), png(Image.fromarray(relief(details))))


@lru_cache(None)
def grain(kind):
    n = 256
    rng = np.random.default_rng(dog.SEED + len(kind))

    def noise(k):
        h = gaussian_filter(rng.standard_normal((n, n)), k, mode="wrap")
        return h / h.std()

    if kind == "nose":
        from scipy.spatial import cKDTree

        d = (
            cKDTree(rng.uniform(0, n, (1480, 2)), boxsize=n)
            .query(np.indices((n, n)).reshape(2, -1).T, k=2)[0]
            .reshape(n, n, 2)
        )
        h = np.tanh((d[:, :, 1] - d[:, :, 0] - 0.5) * 1.5) + 0.12 * noise(0.45)
    else:
        h = 0.52 * noise(0.54) + 0.39 * noise(1.47) + 0.23 * noise(4.7)
    c = np.clip(240 + 10 * h + 3 * noise(17), 0, 255)
    return png(Image.fromarray(c.astype("u1")).convert("RGB")), png(Image.fromarray(relief(h)))
