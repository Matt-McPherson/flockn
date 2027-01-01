"""Branching control surface. Quad stations and saddle openings with a Catmull–Clark limit."""

import numpy as np

from flockn import anatomy as a


class Cage:
    def __init__(self):
        self.p = []
        self.faces = []
        self.cuts = []
        self.limb = []

    def add(self, xyz, weight=0.0):
        start = len(self.p)
        self.p.extend(xyz)
        self.limb.extend(np.broadcast_to(weight, len(xyz)))
        return np.arange(start, len(self.p))

    def cut(self, indices, target):
        self.cuts.append((indices, target))

    def band(self, first, second, skip=()):
        """Quad equivalent of anatomy.bridge except where another band branches off."""
        assert len(first) == len(second)
        for i in range(len(first)):
            if i not in skip:
                j = (i + 1) % len(first)
                self.faces.append((first[i], first[j], second[j], second[i]))

    def reduce(self, big, small):
        """big points ±half an interval from the small point to which they converge."""
        assert len(big) == 2 * len(small)
        for i, s in enumerate(small):
            j = (i + 1) % len(small)
            self.faces.extend(
                [(big[2 * i], big[2 * i + 1], s), (big[2 * i + 1], big[2 * j], small[j], s)]
            )

    def surface(self, game, refine):
        faces, points = self.faces, np.column_stack((self.p, self.limb))
        used, index = np.unique(np.concatenate(faces), return_inverse=True)
        remap = np.full(len(points), -1)
        remap[used] = np.arange(len(used))
        ports = [(remap[idx], target) for idx, target in self.cuts]
        points = points[used]
        count = np.array(list(map(len, faces)))
        for _ in range(1 if game else 2):
            points, quads, ports = split(points, index.ravel(), count, ports)
            index = quads.ravel()
            count = np.full(len(quads), 4)
        # Evaluate one additional density locally at the nape, joints etc. A
        # ring of triangle fans connects adaptive samples without T junctions.
        more = refine(points[quads, :3].mean(1), game)
        for idx, _ in ports:
            more &= ~np.isin(quads, idx).any(1)
        refined, children, _ = split(points, index, count, ports)
        vertex = limit(refined, children)
        vertex[: len(points)] = limit(points, quads)
        for idx, target in ports:
            vertex[idx, :3] = target
            vertex[idx, 3] = np.round(vertex[idx, 3])
        patch = children.reshape(-1, 4, 4)
        midpoint = patch[:, :, 1]
        keep = np.zeros(len(vertex), bool)
        keep[midpoint[more]] = True
        transition = keep[midpoint].any(1) & ~more
        panels = np.vstack((quads[~(more | transition)], patch[more].reshape(-1, 4)))
        triangles = []
        for loop, mids, center in zip(
            quads[transition], midpoint[transition], patch[transition, 0, 2]
        ):
            boundary = []
            for i, mid in zip(loop, mids):
                boundary.append(i)
                if keep[mid]:
                    boundary.append(mid)
            triangles.extend((i, j, center) for i, j in zip(boundary, boundary[1:] + boundary[:1]))
        triangles = np.asarray(triangles, dtype=int).reshape(-1, 3)
        keep[panels] = keep[triangles] = True
        remap = keep.cumsum() - 1
        vertex = vertex[keep]
        return vertex[:, :3].copy(), (remap[panels], remap[triangles]), vertex[:, 3]


def limit(points, quads):
    """Cubic limit mask on interior all-quad surfaces. Ports are set explicitly."""
    corner = quads.ravel()
    edge = np.roll(quads, -1, axis=1).ravel()
    across = np.roll(quads, -2, axis=1).ravel()
    n = np.bincount(corner, minlength=len(points))[:, None]
    result = n**2 * points
    np.add.at(result, corner, 4 * points[edge] + points[across])
    return result / (n * (n + 5))


def split(p, v, count, ports):
    f = np.repeat(np.arange(len(count)), count)
    ends = np.cumsum(count) - 1
    nex = np.arange(len(v)) + 1
    nex[ends] -= count
    prev = np.argsort(nex)
    pairs = np.sort(np.column_stack((v, v[nex])), axis=1)
    edge, e, degree = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    e = e.ravel()
    assert degree.max() == 2
    face = np.add.reduceat(p[v], np.r_[0, ends[:-1] + 1], axis=0) / count[:, None]
    mid = p[edge].mean(axis=1)
    n = np.bincount(v, minlength=len(p))[:, None]
    point = np.zeros_like(p)
    np.add.at(point, v, face[f] + 2 * mid[e])
    point = (point / n + (n - 3) * p) / n
    center = 2 * mid
    np.add.at(center, e, face[f])
    center *= 0.25
    # Open end rings use the prescribed cubic boundary curves, not an implicit cap.
    boundary = edge[degree == 1]
    center[degree == 1] = mid[degree == 1]
    point[boundary] = 0.75 * p[boundary]
    np.add.at(point, boundary, p[boundary[:, ::-1]] * 0.125)
    ei = len(p) + e
    fi = len(p) + len(edge) + f
    quads = np.column_stack((v, ei, fi, ei[prev]))
    middle = {tuple(pair): len(p) + i for i, pair in enumerate(edge) if degree[i] == 1}
    refined = []
    for rim, target in ports:
        insert = [middle[tuple(sorted(pair))] for pair in zip(rim, np.roll(rim, -1))]
        refined.append((np.column_stack((rim, insert)).ravel(), target))
    return np.vstack((point, center, face)), quads, refined


def triangulate(p, patches):
    # Use the short diagonal, keeping winding intact.
    quads, triangles = patches
    q = quads.copy()
    a0, b0, a1, b1 = p[q].transpose(1, 0, 2)
    rotate = ((a0 - a1) ** 2).sum(1) > ((b0 - b1) ** 2).sum(1)
    q[rotate] = np.roll(q[rotate], -1, axis=1)
    return np.vstack((q[:, [0, 1, 2]], q[:, [2, 3, 0]], triangles))


def normals(p, patches):
    v = np.zeros_like(p)
    for f in patches:
        poly = p[f]
        e = a.unit(np.roll(poly, -1, axis=1) - poly)
        h = -np.roll(e, 1, axis=1)
        theta = np.arccos(np.clip((e * h).sum(2), -1, 1))
        face = a.unit(np.cross(e, h).mean(1))
        np.add.at(v, f, face[:, None, :] * theta[:, :, None])
    return a.unit(v)
