"""Support the chest/leg web and spread muscle shear along the moving surface."""

import dog
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from flockn.anatomy import smooth


def bones():
    return {
        k + s: (parent, path[1] * [sign, 1, 1])
        for k, parent, path in [("sleeve", "chest", dog.FRONT), ("ham", "hips", dog.REAR)]
        for s, sign in dog.SIDES
    }


def spread(p, f, w, width=13):
    a, b, c = f.T
    i = np.r_[a, b, c]
    j = np.r_[b, c, a]
    d = np.linalg.norm(p[i] - p[j], axis=1)
    adj = sparse.coo_matrix((1 / d, (i, j)), shape=(len(p),) * 2).tocsr()
    adj += adj.T
    deg = np.asarray(adj.sum(1)).ravel()
    avg = np.bincount(np.r_[i, j], weights=np.r_[d, d], minlength=len(p)) / np.bincount(
        np.r_[i, j], minlength=len(p)
    )
    alpha = (width / avg) ** 2 / deg
    return spsolve(sparse.eye(len(p)) + sparse.diags(alpha) @ (sparse.diags(deg) - adj), w)


def balance(p, f, w, rig, game):
    x, u, v = dog.uv(p)
    w = {k: np.broadcast_to(a, len(p)).copy() for k, a in w.items()}
    for rear, chain in [(False, dog.FORE), (True, dog.HIND)]:
        for side, s in dog.SIDES:
            a, b, c, d = [k + side for k in chain]
            parent = "hips" if rear else "chest"
            total = w[a] + w[b] + w[c] + w[d]
            # Filter over the connected saddle, not across the fold to the chest.
            k = 34.0 if rear else 30.0
            val = spread(p, f, total, k * (1 if game else 1.04))
            val *= smooth(6, 54, s * x) if rear else smooth(8, 42, s * x)
            val = total + smooth(152, 211, v) * smooth(284, 251, v) * (val - total)
            val = np.minimum(val, w[parent] + total)
            w[parent] += total - val
            if rear:
                knee = smooth(221, 302, v - 0.21 * (u - 399))
                heel = smooth(285, 343, v + 0.22 * (u - 455))
                paw = smooth(339, 369, v)
            else:
                knee = smooth(211, 315, v)
                heel = smooth(310, 361, v)
                paw = smooth(349, 369, v)
            for k, new in zip(
                (a, b, c, d),
                (1 - knee, knee * (1 - heel), knee * heel * (1 - paw), knee * heel * paw),
            ):
                w[k] = val * new
            w[("ham" if rear else "sleeve") + side] = w[a]
            w[a] = np.zeros_like(val)
    return w
