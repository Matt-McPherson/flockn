"""Shared paw control cage and subdivision, adapted from the Pip algorithm."""

import dog
import numpy as np

from flockn import anatomy as a


class Cage:
    """Indexed controls, in millimetres: lateral x, height y, distance forward t."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def vertex(self, p, color):
        i = len(self.v)
        self.v.append([*p, *color])
        return i

    def loop(self, p, color):
        return [self.vertex(q, c) for q, c in zip(p, np.broadcast_to(color, np.shape(p)))]

    def patch(self, idx, mat="coat"):
        self.f.append(idx)
        self.m.append(mat)

    def belt(self, u, v, mat="coat", skip=()):
        assert len(u) == len(v)
        for i in range(len(u)):
            if i not in skip:
                j = (i + 1) % len(u)
                self.patch([u[i], u[j], v[j], v[i]], mat)

    def cap(self, u, p, color, mat):
        v = self.vertex(p, color)
        for i in range(len(u)):
            self.patch([u[i - 1], u[i], v], mat)

    def mesh(self, game, rear, s):
        # Common cage. Round the game control points towards their subdivision
        # positions. The master also gets the edge and face points and new quads.
        v = np.array(self.v)
        f = np.fromiter((i for face in self.f for i in face), int)
        n = np.array(list(map(len, self.f)))
        end = n.cumsum()
        next_ = np.arange(len(f)) + 1
        next_[end - 1] -= n
        prev = np.argsort(next_)
        e, ei, count = np.unique(
            np.sort(np.column_stack((f, f[next_])), axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        ei = ei.ravel()
        assert np.all(count <= 2)
        face = np.repeat(np.arange(len(n)), n)
        centroids = np.add.reduceat(v[f], end - n) / n[:, None]
        mid = v[e].mean(axis=1)
        facepts = centroids[face]
        navg = np.bincount(f, minlength=len(v))[:, None]
        disp = np.zeros_like(v)
        np.add.at(disp, f, facepts + 2 * mid[ei] - 3 * v[f])
        disp /= np.maximum(navg, 1) ** 2
        disp[np.unique(e[count == 1])] = 0
        mats = np.array(self.m)
        if game:
            points = v + disp * [0.73, 0.73, 0.73, 0.24, 0.24, 0.24]
            poly = self.f
            socket = np.arange(12)
        else:
            edges = mid / 2
            np.add.at(edges, ei, facepts / 4)
            points = np.vstack((v + disp, edges, centroids))
            ext = len(v) + ei
            poly = np.column_stack((f, ext, len(v) + len(e) + face, ext[prev]))
            mats = mats[face]
            socket = np.empty(24, dtype=int)
            socket[::2] = np.arange(12)
            # Boundary edge points get the true interpolating ankle, not the
            # polygon midpoints that an ordinary subdivision would give us.
            rim = {tuple(q): i + len(v) for i, q in enumerate(e) if count[i] == 1}
            socket[1::2] = [rim[tuple(sorted((i, (i + 1) % 12)))] for i in range(12)]
        x, y, t = points[:, :3].T
        y[y < 0.22] = 0
        port = dog.port(game, rear, s)
        center = port.mean(axis=0)
        # A subtle turn out from the pastern, more on the longer hind leg.
        # The relaxed stance staggers the claws and arches, while preserving
        # a small gap at each web. Hind prints are distinctly narrower.
        release = a.smooth(67.5, 39, y)
        w = (0.94 - 0.03 * release) if rear else 1.0
        length = 0.919 + 0.056 * release if rear else 1.0
        turn = (0.036 if rear else 0.025) + 0.006 * s
        ext = a.smooth(36, 85, t)
        advance = (1.35 * np.sin(0.11 * x + 0.16 * s) + 0.59 * np.cos(0.19 * x - 0.6 * rear)) * ext
        xyz = np.column_stack(
            (
                center[0] + s * (w * x + np.maximum(t - 8, 0) * turn * release),
                y * (1.0 - 0.064 * rear * release),
                center[2] - (t + advance) * length,
            )
        )
        idx = (3 * len(port) // 4 + s * np.arange(len(port))) % len(port)
        xyz[socket] = port[idx]
        color = pigment(points, rear, s)
        color[socket] = dog.PINK
        # Split non-planar faces on their shorter diagonal. Smooth normals
        # across the material changes before separating the three materials.
        ntri = n == 3 if game else np.zeros(len(poly), dtype=bool)
        quads = np.array([q for q in poly if len(q) == 4]) if game else poly
        d = xyz[quads[:, :2]] - xyz[quads[:, 2:]]
        d2 = np.einsum("ijk,ijk->ij", d, d)
        flip = d2[:, 0] > d2[:, 1]
        quads[flip] = np.roll(quads[flip], -1, axis=1)
        tri = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
        if game:
            tri = np.vstack((tri, [q for q in poly if len(q) == 3]))
        groups = np.concatenate((mats[~ntri], mats[~ntri], mats[ntri]))
        soup = a.surface(xyz, tri[:, ::-s], color)
        for mat in ("coat", "pad", "claw"):
            yield mat, soup[groups == mat]


def pigment(points, rear, s):
    # Delicate tawny fleck over the cream hairs; the underside has a cooler,
    # mottled finish. Material-level grain is supplied by the assembly bake.
    x, y, t = points[:, :3].T
    col = points[:, 3:]
    phase = np.random.default_rng(dog.SEED + 11 * rear + s).uniform(0, 2 * np.pi)
    veil = (
        0.66 * np.cos(x * 0.22 - 0.07 * y + 0.11 * t + phase)
        + 0.35 * np.sin(0.18 * t - 0.22 * y)
        + 0.48 * np.sin(0.61 * x + 0.19 * t - 0.27 * y + phase)
        + 0.36 * np.cos(0.82 * t - 0.7 * y + 0.2 * x)
    )
    pebble = np.cos(0.62 * x - 0.93 * t + phase) * np.sin(1.28 * x + 0.67 * t + 2 * y)
    grain = a.smooth(9, 3, y) * (0.096 * pebble) + 0.031 * veil
    return np.clip(col * (1 + grain[:, None]), 0, 1)
