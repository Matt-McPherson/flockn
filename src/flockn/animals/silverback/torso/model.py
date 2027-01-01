"""Basalt torso: bind-space procedural loft. Coordinates in mm."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import rgb, shell, smooth

# Longitudinal sections: z, center-y, horizontal radius, vertical radius.
SECTIONS = np.array(
    [
        [-415, 890, 35, 72],
        [-380, 865, 170, 185],
        [-300, 850, 275, 265],
        [-190, 835, 330, 304],
        [-70, 814, 337, 303],
        [60, 790, 320, 290],
        [210, 748, 297, 272],
        [355, 699, 278, 252],
        [465, 690, 246, 224],
        [555, 690, 170, 160],
        [607, 690, 28, 32],
    ],
    float,
)


def parts(game=False):
    n, m = (40, 70) if game else (104, 150)
    z = np.linspace(SECTIONS[0, 0], SECTIONS[-1, 0], m)
    cy, rx, ry = [PchipInterpolator(SECTIONS[:, 0], SECTIONS[:, i])(z) for i in (1, 2, 3)]
    a = np.arange(n) * 2 * np.pi / n
    rings = []
    colors = []
    for k, zz in enumerate(z):
        x = rx[k] * np.cos(a)
        y = cy[k] + ry[k] * np.sin(a)
        # A continuous raised trapezius/nape, falling away to shoulder roots
        # and down the back, rather than a separately intersecting sphere.
        top = np.maximum(np.sin(a), 0) ** 2
        hump = 145 * np.exp(-(((zz + 230) / 205) ** 2)) * np.exp(-((x / 240) ** 2)) * top
        y = y + hump
        # Paired shallow pectoral volumes on the forward part of the same
        # surface; their separation makes a restrained sternum cleft.
        lobe = np.exp(-(((x - 110) / 95) ** 2)) + np.exp(-(((x + 110) / 95) ** 2))
        chest = np.exp(-(((zz + 350) / 68) ** 2)) * np.exp(-(((y - 835) / 130) ** 2))
        front = zz - 55 * lobe * chest
        rings.append(np.stack([x, y, front], axis=1))
        saddle = smooth(-5, 115, zz) * smooth(-0.35, 0.35, np.sin(a))
        base = rgb("302727")
        silver = rgb("a09995")
        colors.append(base[None, :] * (1 - saddle[:, None]) + silver[None, :] * saddle[:, None])
    body = shell(np.array(rings), np.array(colors))
    center = body[:, :, :3].mean(axis=1)
    # Split on existing faces: no overlapping shell or detached chest pieces.
    skin = (
        (center[:, 2] < -335)
        & (np.abs(center[:, 0]) < 235)
        & (center[:, 1] > 700)
        & (center[:, 1] < 975)
    )
    hide = body[skin].copy()
    hide[:, :, 6:9] = rgb("483d39")
    yield "torso_barrel", "fur", body[~skin]
    yield "torso_breast", "skin", hide


def weights(name, p):
    p = np.asarray(p)
    t = smooth(-30, 370, p[:, 2])
    return {"pelvis": t, "chest": 1 - t}
