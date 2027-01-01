"""Procedural in-place Coppercap motion, XYZ Euler degrees and mm."""

import numpy as np
import rig
from scipy.spatial.transform import Rotation as R

# Scuttle stance travels +Z in local space; move actor -Z externally.
SPEED = 50.0


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def align(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.clip(np.dot(a, b), -1, 1)
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return R.from_rotvec(axis * np.pi)
    if np.linalg.norm(v) < 1e-10:
        return R.identity()
    return R.from_rotvec(v / np.linalg.norm(v) * np.arctan2(np.linalg.norm(v), c))


def solve(points, target, body_rotation):
    """Two-link analytic IK to ankle; preserve terminal foot world direction."""
    h, k, a, f = points
    end = target - body_rotation.inv().apply(f - a)
    d = end - h
    dist = np.linalg.norm(d)
    direction = d / max(dist, 1e-9)
    l1 = np.linalg.norm(k - h)
    l2 = np.linalg.norm(a - k)
    dist = np.clip(dist, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6)
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    bend = k - h - direction * np.dot(k - h, direction)
    if np.linalg.norm(bend) < 1e-8:
        bend = np.cross(direction, [0, 0, 1])
    bend /= np.linalg.norm(bend)
    newk = h + direction * along + bend * np.sqrt(max(0, l1 * l1 - along * along))
    newa = h + direction * dist
    q1 = align(k - h, newk - h)
    q2 = align(a - k, newa - newk)
    return q1, q1.inv() * q2, q2.inv() * body_rotation.inv()


def pose(clip, u):
    if clip not in rig.FRAMES:
        raise ValueError(clip)
    u = float(u) % 1.0
    t = 2 * np.pi * u
    rot = {}
    delta = {}
    body = np.zeros(3)
    angles = np.zeros(3)
    if clip == "Watch":
        look = smooth((u - 0.12) / 0.15) * (1 - smooth((u - 0.55) / 0.18))
        angles = np.array([2 * look, 9 * look, -6 * look])
        body[1] = 0.6 * np.sin(t) ** 2
    elif clip == "Scuttle":
        body[1] = 0.8 * np.sin(2 * t) ** 2
        angles[2] = 1.3 * np.sin(t)
    else:
        # Parabolic ballistic flight between rapid crouch and landing compression.
        if u < 0.2:
            body[1] = -7 * smooth(u / 0.2)
        elif u < 0.64:
            f = (u - 0.2) / 0.44
            body[1] = -7 + 82 * 4 * f * (1 - f)
        else:
            body[1] = -7 * (1 - smooth((u - 0.64) / 0.22))
        angles[0] = -5 * smooth((u - 0.2) / 0.08) * (1 - smooth((u - 0.55) / 0.09))
    rot["thorax"] = angles
    delta["thorax"] = body
    rot["abdomen"] = np.array([-angles[0] * 0.35, 0, -angles[2] * 0.35])
    qb = R.from_euler("xyz", angles, degrees=True)
    for tag, points in rig.chains():
        target = points[3].copy()
        if clip == "Scuttle":
            phase = (u + (0.5 if (int(tag[1]) + (tag[0] == "L")) % 2 else 0)) % 1
            stance = 0.65
            stride = SPEED * (rig.FRAMES[clip] / rig.FPS) * stance
            if phase < stance:
                target[2] += stride * (phase / stance - 0.5)
            else:
                s = (phase - stance) / (1 - stance)
                target[2] += stride * (0.5 - smooth(s))
                target[1] += 8 * np.sin(np.pi * s) ** 2
        elif clip == "Leap":
            tuck = smooth((u - 0.2) / 0.07) * (1 - smooth((u - 0.56) / 0.08))
            target[1] += max(0, body[1]) * 0.8 + 14 * tuck
            target[0] *= 1 - 0.13 * tuck
        # solve in thorax-local orientation, expressed in bind world coordinates
        local = rig.BODY + qb.inv().apply(target - rig.BODY - body)
        q1, q2, q3 = solve(points, local, qb)
        for role, q in zip(("hip", "knee", "ankle"), (q1, q2, q3)):
            rot[role + tag] = q.as_euler("xyz", degrees=True)
    return rot, delta
