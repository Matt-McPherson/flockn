"""Basalt drake. Positive Y up, snout -Z. Keyed in place about fitted sockets."""

from math import cos, sin, tau

import dragon as d
import numpy as np
from head import face
from scipy.spatial.transform import Rotation

FPS = 30
CLIPS = {"Watch": 150, "Threat": 96, "Fly": 60, "Glide": 120}
RAILS = [14, 16, 18, 20, 22, 24, 26, 28, 29.5]
SPINE = ["head", "nape", "neck", "throat", "chest", "back", "hips"] + [
    "tail" + str(i) for i in range(8)
]
STATIONS = [0.65, 2.5, 4.65, 6.2, 8.7, 11.2, *RAILS]


def bones():
    b = {}

    def add(k, parent, p):
        b[k] = (parent, np.array(p, float))

    add("root", None, [0, 0, 0])
    add("hips", "root", d.TABLE[14, :3])
    parent = "hips"
    for k, t in zip(SPINE[5::-1], STATIONS[5::-1]):
        add(k, parent, face.HEAD if k == "head" else d.shape(t)[:3])
        parent = k
    add("jaw", "head", face.JAW)
    parent = "hips"
    for i, t in enumerate(RAILS[1:]):
        add("tail" + str(i), parent, d.shape(t)[:3])
        parent = "tail" + str(i)
    for side, s in d.SIDE:

        def put(k, parent, p):
            add(k + side, parent, np.array(p) * [s, 1, 1])

        put("fore", "chest", [72, 206, -138])
        put("foreB", "fore" + side, [171, 145, -38])
        put("forePaw", "foreB" + side, [207, 31, -104])
        put("rear", "hips", [62, 211, 205])
        put("rearB", "rear" + side, [126, 147, 167])
        put("hock", "rearB" + side, [146, 85, 283])
        put("rearPaw", "hock" + side, [148, 32, 294])
        put("arm", "chest", d.SHOULDER)
        put("elbow", "arm" + side, d.ELBOW)
        put("wrist", "elbow" + side, d.WRIST)
        for i in range(4):
            put(f"digit{i}", "wrist" + side, d.WRIST)
    return b


def gesture(clip, u):
    t = tau * u
    air = clip in ("Fly", "Glide")
    fly = clip == "Fly"
    threat = clip == "Threat"
    breathe = 0.78 * sin(2 * t) + 0.22 * sin(t + 0.29)
    hiss = (
        np.interp(
            u,
            [0, 0.13, 0.22, 0.34, 0.53, 0.62, 0.77, 0.93, 1],
            [0, 0, 0.23, 0.93, 1, 0.85, 0.23, 0, 0],
        )
        if threat
        else 0.0
    )
    hiss = hiss**2 * (3 - 2 * hiss)
    m = {}
    move = {}
    beat = sin(t) if fly else 0.078 * sin(t)
    lag = sin(t - 0.63) if fly else 0.1 * sin(t - 0.48)
    pitch = cos(t - 0.21) if fly else 0.1 * cos(t)
    if not air:
        scan = sin(t + 0.11) - 0.23 * sin(2 * t + 0.22)
        scan *= 1.0 - 0.77 * hiss
        move["chest"] = [0, 3.1 * breathe - 5 * hiss, -2 * hiss]
        m["throat"] = (0.84 * breathe + 4 * hiss, 1.55 * scan, 0)
        m["neck"] = (1.41 * breathe + 3.8 * hiss, 2.45 * scan, 0.67 * scan)
        m["nape"] = (-0.85 * breathe - 1.5 * hiss, 3.5 * scan, 1.3 * scan)
        m["head"] = (
            -2.35 + 1.1 * cos(2 * t) + 2.9 * hiss,
            6.1 * scan + 0.8 * sin(3 * t),
            2.4 * scan - 2.1 * hiss,
        )
        m["jaw"] = (
            -20.5 * hiss * (0.98 + 0.02 * cos(t * 9)) - 0.32 * (1 + sin(2 * t)) * (1 - hiss),
            0,
            0,
        )
    else:
        move["hips"] = [0, 80 - 43 * beat + 6 * sin(2 * t), 0]
        m["hips"] = (2.2 * pitch, 0, (2 if fly else 4) * sin(t))
        m["throat"] = (-9 + 0.87 * pitch, 0, 0)
        m["neck"] = (-7 + 1.48 * lag, 1.2 * sin(t), 0)
        m["nape"] = (3.0, 1.0 * sin(t), 0)
        m["head"] = (11 - 2 * pitch - lag, 3 * sin(t), -2 * sin(t))
        m["jaw"] = (-0.84, 0, 0)
    for i in range(8):
        wave = sin(t - 0.61 * i)
        x = [-9, -3.4, 1, 2, 1.8, 1, 0.6, 1][i] + 1.19 * wave if air else (0.24 + 0.08 * i) * wave
        m["tail" + str(i)] = (x, (1.35 + 0.54 * i) * sin(t - 0.51 * i - 0.6), 0.76 * wave)
    for side, s in d.SIDE:
        if not air:
            move["fore" + side] = -np.array(move["chest"])
            m["arm" + side] = (0, s * (-29 + 9 * hiss), s * (1.5 + 0.95 * breathe + 8 * hiss))
            m["elbow" + side] = (0, s * (2.0 - hiss), s * (-3 + 1.4 * hiss))
            m["wrist" + side] = (
                1 + 0.35 * breathe,
                -s * 5,
                s * (1.0 - 0.65 * breathe - 1.75 * hiss),
            )
        else:
            m["arm" + side] = (-1.7 * pitch, s * (-2 + beat), s * (-3 + 23 * beat))
            m["elbow" + side] = (-1.2 * pitch, s * 1.7 * lag, s * (2 + 6 * lag))
            m["wrist" + side] = (5 * pitch, s * (2 - 1.6 * pitch), s * (4 + 12 * (lag - beat)))
            for i in range(4):
                m[f"digit{i}" + side] = (
                    (i - 1.4) * pitch,
                    s * (i - 2) * lag,
                    s * (1.7 - 0.35 * i) * lag,
                )
            m["fore" + side] = (-17 + 1.7 * beat, -s * 22, -s * 7)
            m["foreB" + side] = (-57, -s * 6, -s * 7)
            m["forePaw" + side] = (-29 - 1.2 * lag, 0, 0)
            m["rear" + side] = (-61 + beat, -s * 11, -s * 6)
            m["rearB" + side] = (34, -s * 3, 0)
            m["hock" + side] = (-39, 0, 0)
            m["rearPaw" + side] = (-38 - 1.5 * lag, 0, 0)
    return m, move


def animate(rig):
    result = {}
    for clip, frames in CLIPS.items():
        rots = []
        offsets = []
        for i in range(frames):
            m, move = gesture(clip, i / frames)
            q = Rotation.from_euler(
                "xyz", [m.get(k, [0, 0, 0]) for k in rig], degrees=True
            ).as_quat()
            if rots:
                q[(q * rots[-1]).sum(1) < 0] *= -1
            rots.append(q)
            offsets.append(
                [
                    (o - (rig[parent][1] if parent else 0.0) + move.get(k, 0.0)) * d.SCALE
                    for k, (parent, o) in rig.items()
                ]
            )
        result[clip] = np.array(rots + rots[:1]), np.array(offsets + offsets[:1])
    return result
