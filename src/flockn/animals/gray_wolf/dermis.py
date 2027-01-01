"""UV charts, atlas packing and relief maps for bare skin, pads and nose."""

from functools import lru_cache

import dog
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from flockn.anatomy import unit
from flockn.retopo import png


@lru_cache(None)
def field(seed):
    return np.random.default_rng(dog.SEED + seed).standard_normal((91, 91, 91)).astype("f")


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
