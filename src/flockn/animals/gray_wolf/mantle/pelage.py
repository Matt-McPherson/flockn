"""Broad colour in sRGB before the lead's fibre maps and winter groom."""

import numpy as np
from dog import PINK, SEED, collar, uv

from flockn.anatomy import grad, mix, rgb
from flockn.anatomy import smooth as sm


def bell(t, r):
    return np.exp(-np.square(t / r))


def nape(u, v):
    # Profile distance from the throat--nuchal port, in side pixels.
    return (48 * (u - 125.0) + 33 * (v - 105.0)) / np.hypot(48, 33)


def fleck(p):
    # Fixed seed, 3D continuous and LOD independent. Break up major markings
    # without baking high-frequency guard hairs into the sparse base mesh.
    rng = np.random.default_rng(SEED)
    d = p @ rng.normal(size=(3, 14)) + rng.uniform(-400, 400, 14)
    return np.sin(d / np.geomspace(11, 48, 14)).sum(1) / np.sqrt(7)


def coat(p, pad=0.0):
    sx, u, v = uv(p)
    x = abs(sx)
    noise = fleck(p)
    w = (
        np.sin(0.13 * u + 0.026 * sx - 0.08 * v)
        + 1.5 * np.cos(0.074 * u + 0.053 * x + 0.23 * v)
        + 2.3 * noise
    )
    h = v + w
    # Grizzled cape, ecru rib skirt and warm moose-brown flank.
    line = np.interp(
        u,
        [120, 180, 219, 243, 285, 320, 346, 375, 404, 428, 450],
        [122, 137, 155, 148, 126, 125, 134, 145, 141, 151, 164],
    )
    g = h - line
    body = grad(
        g,
        -64,
        "423d3a",
        -43,
        "383536",
        -23,
        "403b3c",
        -9,
        "574c46",
        4,
        "76665a",
        17,
        "958270",
        32,
        "ae9981",
        53,
        "c6b097",
        85,
        "cdbda6",
        107,
        "c5b49e",
    )
    # Narrow dark rim sweeping down from the back to behind the scapula.
    edge = h - np.interp(u, [195, 214, 227, 244, 260, 275, 289], [152, 162, 144, 129, 122, 113, 97])
    cape = sm(198, 231, u) * sm(302, 276, u)
    body = mix(body, rgb("302c2e"), cape * bell(edge - 4, 11))
    # Pale, fragmented mantle overhanging the rim.
    stripe = u - 215 - 0.22 * (v - 130) + 0.85 * w
    silver = grad(h, 80, "554e4b", 90, "766b60", 103, "978d80", 117, "938375", 154, "a79882")
    tongue = sm(4, -13, edge) * sm(302, 269, u) * sm(191, 221, u)
    body = mix(body, silver, tongue * 0.90)
    body = mix(body, rgb("372f2d"), 0.87 * bell(stripe + 6, 7.5) * bell(v - 126, 46))
    body = mix(body, rgb("c6b59e"), 0.81 * bell(stripe - 4, 6.8) * bell(v - 127, 41))
    silver_tips = bell(edge + 11, 6) * sm(215, 240, u) * sm(295, 267, u)
    body = mix(body, rgb("c1b298"), 0.6 * silver_tips)
    # Buff chin to smoked chest, a diagonal band running under the cheek.
    neck = grad(
        h,
        65,
        "59514b",
        88,
        "675a4e",
        112,
        "877565",
        134,
        "907c6c",
        151,
        "998775",
        166,
        "ad9881",
        193,
        "cfbca5",
        223,
        "d7c9b5",
    )
    bib = nape(u, v) + 0.65 * w - 0.0011 * x * x
    neck = mix(neck, rgb("675647"), 0.66 * bell(bib - 15, 13) * sm(111, 156, v))
    neck = mix(neck, rgb("d3bb9d"), 0.66 * bell(x, 47) * sm(145, 181, v))
    body = mix(body, neck, sm(212, 162, u + 0.42 * (v - 145)))
    # Hide the strong dorsal midline on the croup in a broken pale ticking.
    body = mix(body, rgb("92816d"), 0.64 * bell(h - 108, 12) * sm(294, 354, u) * sm(447, 412, u))
    flank = (u - 372) + 0.24 * (v - 161) + 0.6 * w
    body = mix(body, rgb("695643"), 0.65 * bell(flank, 17) * bell(v - 171, 42))
    body = mix(
        body, rgb("564639"), 0.78 * bell(u - 432 + 0.49 * (v - 135) + w, 12) * bell(v - 136, 23)
    )
    # Golden elbows and hams with pale inner feathers.
    front = grad(
        h,
        115,
        "786858",
        157,
        "95806c",
        198,
        "c1a789",
        224,
        "cda372",
        239,
        "cdaf8c",
        259,
        "d6c5af",
        298,
        "d8cab8",
        356,
        "d6c7b4",
    )
    arm = sm(118, 201, v) * sm(146, 177, u) * sm(221, 197, u - 0.18 * (v - 192))
    arm = np.maximum(arm, sm(226, 255, v) * sm(270, 220, u))
    front = mix(front, rgb("d7c6b3"), sm(182, 157, u + 0.3 * w) * sm(148, 214, v))
    body = mix(body, front, arm)
    hind = grad(
        h,
        145,
        "8f795f",
        177,
        "af9477",
        203,
        "b19981",
        229,
        "bfa07c",
        249,
        "c4a278",
        277,
        "c9b296",
        301,
        "d1c1af",
        351,
        "cdbda9",
    )
    pale = sm(388, 355, u - 0.8 * (v - 230))
    hind = mix(hind, rgb("d9c9b6"), np.maximum(0.67 * pale, sm(401, 443, u) * sm(247, 199, v)))
    body = mix(body, hind, sm(145, 209, h) * sm(326, 382, u))
    # Pale inner legs and ventral underside. Deeper brown behind the dew pad.
    inside = sm(95, 38, x) * sm(175, 248, v)
    body = mix(body, rgb("d6c6b2"), 0.72 * inside)
    body = mix(body, rgb("b49b82"), 0.6 * bell(h - 344, 10) * sm(185, 201, u) * sm(217, 203, u))
    fine = 0.6 * np.sin(0.57 * u - 0.19 * v + 0.051 * sx + 0.48 * w) + 0.4 * np.cos(
        0.41 * u + 0.18 * v - 0.12 * sx - 0.4 * w
    )
    value = noise * (0.025 + 0.026 * sm(237, 121, v)) + (0.018 + 0.028 * sm(229, 107, v)) * fine
    body = np.clip(body + value[:, None], 0, 1)
    body = mix(body, rgb("4c4038"), pad)
    body = mix(body, PINK, sm(353, 368.8, v))
    return mix(collar(p), body, sm(0.01, 22, nape(u, v)))


def brush_color(p, t, caudal):
    noise = fleck(p)
    ridge = caudal + 0.11 * noise
    brush = grad(
        ridge,
        -1,
        "bfa689",
        -0.65,
        "ad9271",
        -0.2,
        "977d63",
        0.36,
        "87715a",
        0.61,
        "635244",
        0.84,
        "423b3c",
        1.17,
        "2e292a",
    )
    brush = mix(rgb("574c44"), brush, sm(0.6, 2.8, t))
    brush = mix(brush, rgb("272324"), sm(5.83, 6.82, t + 0.14 * noise - 0.13 * caudal))
    return np.clip(brush + (0.05 - 0.032 * sm(5.9, 7, t))[:, None] * noise[:, None], 0, 1)
