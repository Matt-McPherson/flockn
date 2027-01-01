"""Closed primitives for the gull, pelican and parrot's leg plumage."""

import math
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

X, Y, Z = np.eye(3)
BOTH = (-1, 1)
TAU = math.tau
_batch = ContextVar("parts")


@contextmanager
def batch():
    """Keep procedural swatch buffers local to one part, even on exceptions."""
    parts = {}
    token = _batch.set(parts)
    try:
        yield parts
    finally:
        _batch.reset(token)


def pieces():
    return _batch.get()


def unit(d):
    return d / np.linalg.norm(d)


def add(mat, vertices, faces):
    """Orient each closed solid outwards before batching flat shaded triangles."""
    tri = np.asarray(vertices)[np.asarray(faces)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.einsum("ij,ij->", tri[:, 0], normal) < 0:
        tri = tri[:, ::-1]
    pieces().setdefault(mat, []).append(tri)


def sweep(mat, rows, loop=False):
    """Connect polygonal sections with consistent winding, including toroidal solids."""
    rows = np.asarray(rows)
    m, n, _ = rows.shape
    faces = []
    for i in range(m if loop else m - 1):
        l, r = i * n, (i + 1) % m * n
        for j in range(n):
            k = (j + 1) % n
            faces.extend(((l + j, l + k, r + k), (r + k, r + j, l + j)))
    if not loop:
        for i in range(1, n - 1):
            faces.extend(((0, i + 1, i), (-n, i - n, i + 1 - n)))
    add(mat, rows.reshape(-1, 3), faces)


def axes(d, up):
    d = unit(d)
    u = unit(np.cross(up if abs(d @ up) < 0.998 else Z, d))
    return u, np.cross(d, u), d


def turn(mat, p, axis, profile, n=12, loop=False, phase=0):
    u, v, d = axes(axis, Y)
    rays = np.array(
        [math.cos(i * TAU / n + phase) * u + math.sin(i * TAU / n + phase) * v for i in range(n)]
    )
    sweep(mat, [p + t * d + r * rays for t, r in profile], loop)
