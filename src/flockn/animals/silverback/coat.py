"""Sweep tapered locks directly over the fur shells."""

import hashlib

import numpy as np
from rig import SEED

from flockn.anatomy import unit


def dress(artist, game):
    for name, mat, T in artist.parts(game=game):
        if mat == "fur":
            T[:, :, 6:9] *= np.array([0.72, 0.78, 0.81])
            if name.startswith("arms"):
                y = T[:, :, 1].copy()
                T[:, :, 1] += 57 * np.clip((y - 855) / 195, 0, 1) ** 2
        if name == "torso_breast":
            T[:, :, 6:9] *= 0.85
        yield name, mat, T
        if mat != "fur":
            continue
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) + SEED
        rng = np.random.default_rng(seed)
        A, B, C = T[:, :, :3].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
        face = name.startswith("face")
        torso = name.startswith("torso")
        count = int(area.sum() * (0.0021 if game else 0.009) * (2 if face else 1))
        if count < 4:
            continue
        selected = T[rng.choice(len(T), count, p=area / area.sum())]
        b = rng.uniform(size=(count, 2))
        b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]
        sample = np.einsum("ij,ijk->ik", np.c_[1 - b.sum(1), b], selected)
        p = sample[:, :3]
        N = unit(sample[:, 3:6])
        color = sample[:, 6:]
        x, y, z = p.T
        if name == "face_skull":
            keep = ~((p[:, 2] < -460) & (np.abs(p[:, 0]) < 144) & (p[:, 1] < 1190))
            p, N, color = p[keep], N[keep], color[keep]
            count = len(p)
            x, y, z = p.T
        if not face:
            keep = p[:, 1] > 95
            if name.startswith("arms"):
                keep &= N[:, 1] < 0.999
            p, N, color = p[keep], N[keep], color[keep]
            count = len(p)
            x, y, z = p.T
            if count == 0:
                continue
        down = np.zeros_like(p)
        down[:, 1] = -1
        if face:
            top = np.clip((y - 1120) / 115, 0, 1)
            down[:, 0] = x * 0.0011
            down[:, 1] += 1.42 * top
            down[:, 2] = 0.22 + top * 0.8
        elif torso:
            down[:, 2] = 0.79
        elif name.startswith("arms"):
            down[:, 2] = np.where(y > 570, 0.26, -0.52)
            down[:, 0] += np.sign(x) * np.clip((y - 825) / 175, 0, 1) * 0.89
        else:
            down[:, 2] = 0.32
        down[:, 0] += 0.19 * np.sin(y * 0.031 + z * 0.013)
        down[:, 2] += 0.17 * np.sin(x * 0.025 + y * 0.012)
        D = unit(down - N * (N * down).sum(1)[:, None] + N * 0.23 + rng.normal(size=p.shape) * 0.11)
        side = unit(np.cross(D, N))
        length = rng.uniform(0.5, 1.28, (count, 1)) * (34 if face else 61)
        w = length * rng.uniform(0.019, 0.077, (count, 1)) * (1.61 if game else 1)
        root = p - N * w * 0.43
        tip = p + D * length
        mid = p + D * length * 0.43 + N * w * 0.48
        if not game:
            v = np.stack(
                [
                    root - side * w,
                    root + side * w,
                    mid - side * w * 0.67,
                    mid + side * w * 0.67,
                    tip,
                ],
                axis=1,
            )
            f = [[0, 1, 2], [2, 1, 3], [2, 3, 4]]
            values = [0.76, 0.8, 1.03, 0.98, 1.19]
        else:
            v = np.stack([root - side * w, root + side * w, tip], axis=1)
            f = [[0, 1, 2]]
            values = [0.81, 0.81, 1.18]
        col = np.clip(
            color[:, None, :]
            * rng.uniform(0.67, 1.37, (count, 1, 1))
            * np.array(values)[None, :, None],
            0,
            1,
        )
        normal = unit(N + 0.055 * rng.normal(size=N.shape))
        tri = np.concatenate((v, np.broadcast_to(normal[:, None, :], v.shape), col), axis=2)[
            :, f
        ].reshape(-1, 3, 9)
        a, b, c = tri[:, :, :3].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * tri[:, 0, 3:6]).sum(1) < 0
        tri[flip] = tri[flip, ::-1]
        yield name + "_fibers", "hair", tri
