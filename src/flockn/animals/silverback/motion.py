"""Basalt gait: world-planted knuckles and soles. Millimetres, seconds."""

import numpy as np
import rig
from scipy.spatial.transform import Rotation as R

BIAS = 57.0
SPEED = 356.0
STANCE = 0.66
PERIOD = rig.FRAMES["Stride"] / rig.FPS


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def window(u, a, b, c, d):
    return smooth((u - a) / (b - a)) * (1 - smooth((u - c) / (d - c)))


def phase(u, side, kind):
    return (u + (0.5 if side == "L" else 0) + (0.20 if kind == "leg" else 0)) % 1


def align(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    return R.from_quat([*v, 1 + np.dot(a, b)])


def ik(P, org, basis, target):
    a, b, c, _ = P
    line = target - org
    d = np.linalg.norm(line)
    n = line / d
    A = np.linalg.norm(b - a)
    B = np.linalg.norm(c - b)
    assert abs(A - B) < d < A + B, (P[0], A + B, d)
    t = (d * d + A * A - B * B) / 2 / d
    bend = b - a - (c - a) * np.dot(b - a, c - a) / np.dot(c - a, c - a)
    if a[1] > 900:
        bend += np.array([np.sign(a[0]) * BIAS, 0, 0])
    bend -= n * np.dot(n, bend)
    mid = org + n * t + bend * (np.sqrt(A * A - t * t) / np.linalg.norm(bend))
    Q = align(b - a, mid - org)
    V = align(c - b, target - mid)
    return basis.inv() * Q, Q.inv() * V, V.inv()


def pose(clip, u):
    u %= 1
    t = u * np.pi * 2
    r = {}
    delta = {}
    D = np.zeros(3)
    p = np.zeros(3)
    c = np.zeros(3)
    h = np.zeros(3)
    jaw = 0.0
    if clip == "Survey":
        breath = np.sin(2 * t)
        look = window(u, 0.07, 0.31, 0.49, 0.78)
        tilt = window(u, 0.30, 0.43, 0.55, 0.68)
        h = [4 * look - 3 * tilt, -23 * look + 8 * window(u, 0.64, 0.79, 0.83, 1), -6 * tilt]
        D = [9 * look, 5 * breath, -5 * look]
        c = [1.2 * breath, -2 * look, 0]
        jaw = -1.2 * max(0, breath)
    elif clip == "Stride":
        lean = np.sin(t - 0.4)
        bounce = np.sin(2 * t - 1.4)
        D = [32 * lean, 11 * bounce - 7, 8 * np.sin(2 * t)]
        p = [0, 4 * np.cos(t), -2.1 * lean]
        c = [-1.1 * bounce, -8 * np.cos(t), 4 * lean]
        h = [-4 + 2 * np.sin(2 * t + 0.5), 4 * np.cos(t), -1.1 * lean]
    elif clip == "Roar":
        load = window(u, 0.02, 0.18, 0.21, 0.35)
        call = window(u, 0.205, 0.34, 0.70, 0.86)
        settle = window(u, 0.73, 0.85, 0.87, 1)
        shudder = np.sin(9 * t) * call
        D = [0, 13 * call - 31 * load - 10 * settle, 31 * call - 19 * load]
        c = [3 * call - 4 * load + 0.38 * shudder, 0, 0]
        h = [17 * call - 13 * load - 6 * settle + shudder, -5 * call, 2 * call]
        jaw = -26 * window(u, 0.24, 0.35, 0.64, 0.82) + 1.2 * shudder
    else:
        raise KeyError(clip)
    r.update(pelvis=p, chest=c, head=h, jaw=[jaw, 0, 0])
    delta["pelvis"] = D
    Q = R.from_euler("xyz", p, degrees=True)
    V = Q * R.from_euler("xyz", c, degrees=True)
    pelvis = rig.PELVIS + D
    chest = pelvis + Q.apply(rig.CHEST - rig.PELVIS)
    for side, kind, P in rig.chains():
        arm = kind == "arm"
        joints = ["shoulder", "elbow", "wrist"] if arm else ["hip", "knee", "ankle"]
        basis = V if arm else Q
        org = chest + V.apply(P[0] - rig.CHEST) if arm else pelvis + Q.apply(P[0] - rig.PELVIS)
        target = P[2].copy()
        if clip == "Stride":
            x = phase(u, side, kind)
            step = SPEED * PERIOD * STANCE
            if x < STANCE:
                target[2] += step * (x / STANCE - 0.5)
            else:
                l = (x - STANCE) / (1 - STANCE)
                swing = np.sin(l * np.pi) ** 2
                target[2] += step * (0.5 - smooth(l))
                target[1] += (101 if arm else 79) * swing
                target[0] += np.sign(target[0]) * swing * (41 if arm else 13)
        for key, rot in zip(joints, ik(P, org, basis, target)):
            r[key + side] = rot.as_euler("xyz", degrees=True)
    return r, delta


if __name__ == "__main__":
    for action in rig.FRAMES:
        for t in np.linspace(0, 1, 201):
            pose(action, t)
        print(action, "OK")
