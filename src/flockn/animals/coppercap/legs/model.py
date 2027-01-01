"""Coppercap articulated leg geometry, millimetres in shared bind space."""

import numpy as np
import rig
import trimesh

from flockn.anatomy import rgb, surface, tube, unit

D = "241d21"
C = "a9471d"
I = "ffe3bf"
M = "502a25"


def parts(game=False):
    rng = np.random.default_rng(rig.SEED + 17)
    for tag, pts in rig.chains():
        for j, role in enumerate(("upper", "lower", "toe")):
            a, b = pts[j : j + 2]
            axis = unit(b - a)
            span = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            side = unit(np.cross(axis, span))
            other = unit(np.cross(axis, side))
            r0 = ([10.4, 8.2, 4.6] if tag.endswith("0") else [7.4, 6, 3.8])[j]
            r1 = ([8.2, 4.6, 2.2] if tag.endswith("0") else [6, 3.8, 2])[j]
            # End at ground pivot without extending below the ground plane.
            end = b.copy()
            if j == 2:
                end = a + (b - a) * 0.84
            ts = np.array([0, 0.08, 0.20, 0.25, 0.30, 0.31, 0.47, 0.48, 0.54, 0.68, 0.84, 1.0])
            colors = (
                [D, D, D, C, C, I, I, D, D, D, M, D]
                if j == 1
                else [D, D, M, D, D, D, D, D, M, D, D, D]
            )
            rows = []
            for t, col in zip(ts, colors):
                r = (r0 * (1 - t) + r1 * t) * (0.72 if t in (0, 1) else 1)
                rows.append((a + (end - a) * t, r, r, col))
            name = "legs_" + tag + "_" + role
            yield name, "skin", tube(rows, span, N=10 if game else 16)
            if j:
                joint = trimesh.creation.icosphere(subdivisions=1 if game else 2, radius=r0 * 0.79)
                joint.apply_translation(a)
                yield name + "_joint", "skin", surface(joint.vertices, joint.faces, D)
            # tapered, radially splayed physical hairs; attached to same rigid bone
            hairs = []
            for k in range(160 if game else 1300):
                t = rng.uniform(0.08, 0.93)
                angle = rng.uniform(0, 2 * np.pi)
                radial = np.cos(angle) * side + np.sin(angle) * other
                r = r0 * (1 - t) + r1 * t
                p = a + (end - a) * t + radial * r * 0.95
                q = p + radial * rng.uniform(0.8, 2.5) + axis * rng.uniform(2.5, 6)
                q[1] = max(q[1], 0.1)
                w = unit(np.cross(q - p, radial + axis * 0.3)) * 0.10
                normal = unit(np.cross(w, q - p))
                col = rgb(
                    (I if rng.random() < 0.78 else D)
                    if j == 1 and 0.31 < t < 0.47
                    else (
                        (C if rng.random() < 0.65 else M)
                        if j == 1 and 0.25 < t < 0.31
                        else (M if rng.random() < 0.16 else D)
                    )
                )
                hairs.append(
                    np.array(
                        [
                            np.r_[p - w, normal, col],
                            np.r_[p + w, normal, col],
                            np.r_[q, normal, col],
                        ]
                    )
                )
            yield name + "_hair", "hair", np.array(hairs)
            if j == 2:
                tip = trimesh.creation.icosphere(subdivisions=1 if game else 2, radius=1.8)
                tip.apply_translation(b + [0, 1.8, 0])
                yield name + "_tip", "skin", surface(tip.vertices, tip.faces, D)


def weights(name, p):
    fields = name.split("_")
    tag = fields[1]
    role = fields[2]
    return {{"upper": "hip", "lower": "knee", "toe": "ankle"}[role] + tag: 1.0}
