"""In-place 30 Hz actions. Movement of the bird through the world is external."""

from math import cos, sin, tanh, tau

import numpy as np
from scipy.spatial.transform import Rotation

from .pinions import FLIP, SIDES, TILT, rx, ry, rz

FPS = 30
FRAMES = {"Perch": 120, "Launch": 21, "Fly": 10, "Glide": 60, "Land": 21}


def ease(lo, hi, t):
    z = max(0, min(1, (t - lo) / (hi - lo)))
    return z * z * (3 - 2 * z)


def pose(action, f, bones, controls):
    t = f / FRAMES[action]
    perch = action == "Perch"
    gliding = action == "Glide"
    # Landing reverses the joint order, not the wing strokes. The feet do
    # not rotate with the breast until they have left the branch.
    u = {"Launch": t, "Land": 1 - t, "Perch": 0}.get(action, 1.0)
    out = ease(0, 0.72, u)
    air = ease(0.25, 0.96, u)
    tuck = ease(0.36, 0.93, u)
    fold = 1 - out
    phase = tau * t
    beat = tau * ((f - (21 if action == "Launch" else 0)) / 10)
    power = ease(0.22, 0.9, u) * (0 if gliding else 1)
    a = phase if perch else 0.0
    turn = (
        26 * tanh(2.4 * (sin(a) + 0.48 * sin(3 * a))) * ease(0.0, 0.12, t) * ease(1.0, 0.88, t)
        if perch
        else 0.0
    )
    cock = 11 * sin(a * 2) * sin(0.5 * a) ** 2
    peck = 12 * max(0, sin(a * 2)) ** 9 if perch else 0.0
    scan = 2.4 * sin(phase) if gliding else 0.0
    breath = 1.6 * sin(2 * a)
    wave = power * sin(beat - 0.47)
    pitch = -53 * air + breath + 2 * wave - 6 * sin(np.pi * u) ** 2
    look = 43 * air - 1.5 * wave - breath - peck
    m = {
        "body": rx(pitch),
        "neck": rx(0.33 * look) @ ry(turn * 0.32),
        "head": ry(turn * 0.68 + scan) @ rx(0.67 * look) @ rz(cock),
        "jaw": rx(-12 * max(0, sin(3 * a)) ** 14),
        "tail": rx(air * 6 + wave * 6 + 5 * sin(3 * a)) @ ry(5 * sin(a) + scan),
    }
    for side, sg in SIDES:
        m["leg_" + side] = rx(-pitch * (1 - tuck) - tuck * 21)
        m["foot_" + side] = rx(-tuck * 16)
        unhook = ease(0.07, 0.27, u) * (1.0 - ease(0.4, 0.96, u))
        m["toes_" + side] = rx(49 * unhook - 7 * tuck)
        m["rear_" + side] = rx(-45 * unhook + 7 * tuck)
        m["fan_" + side] = ry(sg * (out * 9 + sin(np.pi * u) * 8 + 3 * wave))
    # Shoulder, elbow and wrist lag one another. Calculate their absolute
    # orientations in the flight plane, then emit parent-relative rotations.
    arm = -83 * fold + out * (7 + scan) + power * (43 * sin(beat) + 3)
    elbow = arm + power * (12 * sin(beat - 0.68) - 4)
    wrist = elbow + power * (19 * sin(beat - 1.3) - 5)
    sweep = power * max(0.0, cos(beat))
    A = rz(arm) @ ry(-82 * fold)
    B = rz(elbow) @ ry(28 * fold - 7 * sweep)
    C = rz(wrist) @ ry(-95 * fold - 15 * sweep) @ rx(7 * sweep)
    local = {"arm": A, "elbow": A.T @ B, "wrist": B.T @ C}
    for name, (element, sg, delta) in controls.items():
        r = local[element] if element in local else ry(-delta * fold)
        r = TILT @ r @ TILT.T
        m[name] = r if sg == 1 else FLIP @ r @ FLIP
    # A few cm of recoil in phase opposition to each power stroke.
    travel = np.array([0.0, -12.0 * wave + 3.5 * scan, 0.0])
    # Exact pinning of the ankle during breathing and push-off, even when
    # the artist put the breast center above the hips.
    offsets = {"body": travel}
    for side, _ in SIDES:
        k = "leg_" + side
        h = bones[k][1] - bones["body"][1]
        offsets[k] = (m["body"].T @ (h - travel) - h) * (1.0 - tuck)
    return m, offsets


def bake(bones, controls):
    names = list(bones)
    actions = {}
    for action, count in FRAMES.items():
        rotations = []
        translations = []
        for f in range(count + 1):
            m, delta = pose(action, f, bones, controls)
            rotations.append(Rotation.from_matrix([m.get(n, np.eye(3)) for n in names]).as_quat())
            translations.append(
                [
                    (bones[n][1] - (bones[p][1] if p else 0.0) + delta.get(n, 0.0)) * 0.001
                    for n, (p, _) in bones.items()
                ]
            )
        r = np.array(rotations)
        t = np.array(translations)
        for i in range(count):
            r[i + 1, (r[i] * r[i + 1]).sum(1) < 0] *= -1
        assert np.isfinite(r).all() and np.isfinite(t).all()
        actions[action] = (r, t)
    for a, b in [
        ("Perch", "Perch"),
        ("Perch", "Launch"),
        ("Launch", "Fly"),
        ("Fly", "Fly"),
        ("Glide", "Glide"),
        ("Fly", "Land"),
        ("Land", "Perch"),
    ]:
        qa, ta = actions[a]
        qb, tb = actions[b]
        assert np.allclose(abs((qa[-1] * qb[0]).sum(1)), 1) and np.allclose(ta[-1], tb[0]), (a, b)
    return actions
