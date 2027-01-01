"""Many material references must not multiply the decoded image data."""

import gc
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from flockn import gltf_io
from flockn.binary import GLB
from flockn.gltf_io import Model, linear

RGB = np.arange(16 * 16 * 3, dtype="u1").reshape(16, 16, 3)
MAP_BYTES = RGB.size * 4


def fixture(count=1, dual_use=False):
    # Keep the images tiny so even a regression is safe to run in CI.
    g = GLB()
    images = []
    for pixels in (RGB, 255 - RGB):
        b = io.BytesIO()
        Image.fromarray(pixels).save(b, "PNG")
        images.append({"bufferView": g.view(b.getvalue()), "mimeType": "image/png"})
    # A second image, view and texture ID referring to the same byte range.
    g.views.append(g.views[0 if dual_use else 1].copy())
    images.append({"bufferView": 2, "mimeType": "image/png"})
    attrs = {
        "POSITION": g.add(np.eye(3)),
        "NORMAL": g.add(np.tile([0, 0, 1], (3, 1))),
        "TEXCOORD_0": g.add(np.eye(3, 2), "VEC2"),
        "JOINTS_0": g.add(np.zeros((3, 4)), "VEC4", "u1"),
        "WEIGHTS_0": g.add(np.tile([1, 0, 0, 0], (3, 1)), "VEC4"),
    }
    indices = g.add([0, 1, 2], "SCALAR", "<u2")
    prims = [{"attributes": attrs, "indices": indices, "material": i % 2} for i in range(count)]
    g.doc.update(
        meshes=[{"primitives": prims}],
        nodes=[{"name": "root"}],
        skins=[{"joints": [0], "inverseBindMatrices": g.add(np.eye(4)[None], "MAT4")}],
        images=images,
        textures=[{"source": i} for i in range(3)],
        materials=[
            {
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 1},
                "normalTexture": {"index": i},
            }
            for i in (2, 1)
        ],
    )
    return g.finish()


class TextureTests(unittest.TestCase):
    def test_many_primitives_share_maps(self):
        data = fixture(756)
        with patch.object(Image, "open", wraps=Image.open) as opened:
            m = Model(data)
            self.assertEqual(opened.call_count, 2)
        self.assertEqual(m.faces, 756)
        color, normal = m.prims[0]["tex"], m.prims[0]["normal_tex"]
        for q in m.prims:
            self.assertIs(q["tex"], color)
            self.assertIs(q["normal_tex"], normal)
        self.assertFalse(color.flags.writeable or normal.flags.writeable)
        np.testing.assert_array_equal(color, linear(RGB))
        np.testing.assert_array_equal(normal, (255 - RGB).astype("f") / 127.5 - 1)
        # Legacy image access expects linear RGB, including normal sources.
        self.assertIs(m.images[0], color)
        self.assertIs(m.images[1], m.images[2])
        np.testing.assert_array_equal(m.images[1], linear(255 - RGB))

    def test_dual_use_image(self):
        data = fixture(dual_use=True)
        with patch.object(Image, "open", wraps=Image.open) as opened:
            q = Model(data).prims[0]
            self.assertEqual(opened.call_count, 1)
        np.testing.assert_array_equal(q["tex"], linear(RGB))
        np.testing.assert_array_equal(q["normal_tex"], RGB.astype("f") / 127.5 - 1)

    def test_geometry_only_never_opens_images(self):
        data = fixture()
        with patch.object(Image, "open", side_effect=AssertionError("unexpected texture read")):
            m = Model(data, load_textures=False)
            self.assertEqual(m.images, [])
            self.assertIsNone(m.prims[0]["tex"])
            self.assertIsNone(m.prims[0]["normal_tex"])
            self.assertEqual((m.faces, m.vertices, m.bones), (1, 3, ["root"]))

    def test_budget_precedes_pixel_decode(self):
        data = fixture()
        with (
            patch.object(gltf_io, "_TEXTURE_LIMIT", 2 * MAP_BYTES - 1),
            patch.object(Image.Image, "convert", side_effect=AssertionError("premature decode")),
            self.assertRaisesRegex(MemoryError, "load_textures=False"),
        ):
            Model(data)

    def test_budget_tracks_held_arrays_and_lazy_images(self):
        data = fixture(3)
        gc.collect()
        with patch.object(gltf_io, "_TEXTURE_LIMIT", 2 * MAP_BYTES):
            m = Model(data)
            with self.assertRaises(MemoryError):
                _ = m.images
            held = m.prims[0]["normal_tex"]
            del m
            gc.collect()
            with self.assertRaises(MemoryError):
                Model(data)
            del held
            gc.collect()
            self.assertEqual(Model(data).faces, 3)
