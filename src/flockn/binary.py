"""glTF 2.0 binary container and accessor writer."""

import json
import struct

import numpy as np


def pack_glb(doc, data):
    """Write a single embedded buffer with 4-byte aligned chunks."""
    doc["asset"]["generator"] += " (based on BlockN by Jordan Newman)"
    doc["buffers"] = [{"byteLength": len(data)}]
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    blob = bytes(data) + b"\0" * (-len(data) % 4)
    return (
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(blob), len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(blob), 0x004E4942)
        + blob
    )


class GLB:
    def __init__(self):
        self.buf = bytearray()
        self.views = []
        self.acc = []
        self.doc = {
            "asset": {"version": "2.0", "generator": "FlockN"},
            "accessors": self.acc,
            "bufferViews": self.views,
            "scene": 0,
        }

    def view(self, b, kind=None):
        d = {"buffer": 0, "byteOffset": len(self.buf), "byteLength": len(b)}
        if kind:
            d["target"] = kind
        self.buf += b + b"\0" * (-len(b) % 4)
        self.views.append(d)
        return len(self.views) - 1

    def add(self, a, typ="VEC3", dtype="<f4", kind=None, limits=False):
        ar = np.asarray(a, dtype=dtype)
        d = {
            "bufferView": self.view(ar.tobytes(), kind),
            "componentType": {"<f4": 5126, "u1": 5121, "<u2": 5123, "<u4": 5125}[dtype],
            "count": len(a),
            "type": typ,
        }
        if limits:
            d.update(min=np.atleast_1d(ar.min(0)).tolist(), max=np.atleast_1d(ar.max(0)).tolist())
        self.acc.append(d)
        return len(self.acc) - 1

    def finish(self):
        return pack_glb(self.doc, self.buf)
