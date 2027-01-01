import numpy as np
from scipy.spatial import cKDTree


def crossing(t, u):
    v0 = u[:, 0]
    e1 = u[:, 1] - v0
    e2 = u[:, 2] - v0
    normal = np.cross(e1, e2)
    d = t - v0[:, None, :]
    phi = (d * normal[:, None, :]).sum(-1)
    signed = np.roll(phi, 1, axis=1)
    i, j = np.nonzero(phi * signed < -1.0e-14)
    q = d[i, j] + (d[i, j - 1] - d[i, j]) * (phi[i, j] / (phi[i, j] - signed[i, j]))[:, None]
    x = (np.cross(q, e2[i]) * normal[i]).sum(-1)
    y = (np.cross(e1[i], q) * normal[i]).sum(-1)
    area = (normal[i] * normal[i]).sum(-1)
    out = np.zeros(len(t), bool)
    out[i[(x > 0) & (y > 0) & (x + y < area)]] = True
    return out


def intersections(tri):
    t = tri[:, :, :3]
    centres = t.mean(1)
    lo = t.min(1)
    hi = t.max(1)
    radius = np.linalg.norm(t - centres[:, None, :], axis=2).max(1)
    groups = []
    intersections = []
    for k in np.unique(np.floor(np.log2(radius))):
        i = np.where(np.floor(np.log2(radius)) == k)[0]
        tree = cKDTree(centres[i])
        groups.append((i, tree, radius[i].max()))
        for j, other, r in groups:
            hits = tree.sparse_distance_matrix(other, r + radius[i].max(), output_type="coo_matrix")
            f = i[hits.row]
            g = j[hits.col]
            ok = (
                ((f < g) if i is j else (f != g))
                & (lo[f] <= hi[g]).all(1)
                & (lo[g] <= hi[f]).all(1)
            )
            f = f[ok]
            g = g[ok]
            ok = ~(t[f, :, None, :] == t[g, None, :, :]).all(-1).any((1, 2))
            f = f[ok]
            g = g[ok]
            ok = crossing(t[f], t[g]) | crossing(t[g], t[f])
            intersections.extend(zip(f[ok], g[ok]))
    return np.array(intersections, dtype=int).reshape(-1, 2)
