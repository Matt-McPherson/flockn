"""Public end-to-end checks. Build only into fresh temporary directories."""

import io
import json
import struct
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from motion import validate

from flockn.cli import COLORS, SHOREBIRDS, main
from flockn.gltf_io import Model
from flockn.retopo import split


def document(path):
    raw = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIIII", raw)
    assert (magic, version, size, kind) == (b"glTF", 2, len(raw), 0x4E4F534A)
    return json.loads(raw[20 : 20 + length])


class BirdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name) / "birds with spaces"
        main(["all", "--detail", "both", "--maps", "-o", str(cls.out)])

    def test_standalone_exports(self):
        files = list(self.out.glob("*.glb"))
        self.assertEqual(len(files), 10)
        for path in files:
            doc = document(path)
            self.assertIn("based on BlockN by Jordan Newman", doc["asset"]["generator"])
            for item in doc["buffers"] + doc.get("images", []):
                self.assertNotIn("uri", item)
        for bird in SHOREBIRDS:
            doc = document(self.out / f"{bird}.glb")
            self.assertEqual([n["name"] for n in doc["nodes"]], ["body", "head", "left", "right"])
            self.assertEqual(doc["nodes"][0]["children"], [1])
            self.assertEqual(len(doc["meshes"]), 4)

    def test_rig_and_bakes(self):
        results = []
        for color in COLORS:
            with self.subTest(skin=color):
                master = Model(self.out / f"{color}_master.glb", load_textures=False)
                self.assertEqual(master.faces, 61164)
                self.assertEqual(sum(len(s.f) for s in split(master).values()), master.faces)
                result = validate(color, self.out)
                self.assertEqual(result["frames"], 237)
                self.assertEqual(result["closedParts"], 76)
                self.assertEqual(result["atlasSize"], [512, 512])
                self.assertEqual(result["weightFallbacks"], 0)
                results.append(result)
        self.assertEqual(len({r["geometry"] for r in results}), 1)
        self.assertEqual(len({r["normal"] for r in results}), 1)
        self.assertEqual(len({r["albedo"] for r in results}), 4)

    def test_repeat_and_overwrite_guard(self):
        path = self.out / "gull.glb"
        expected = path.read_bytes()
        path.write_bytes(b"keep me")
        args = ["gull", "-o", str(self.out)]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(args)
        self.assertEqual(path.read_bytes(), b"keep me")
        main([*args, "--force"])
        self.assertEqual(expected, path.read_bytes())

    def test_missing_node(self):
        err = io.StringIO()
        with (
            patch("shutil.which", return_value=None),
            redirect_stderr(err),
            self.assertRaises(SystemExit),
        ):
            main(["parrot", "-o", str(self.out)])
        self.assertIn("Node.js", err.getvalue())

    def test_game_is_not_a_master(self):
        with self.assertRaisesRegex(ValueError, "master"):
            split(Model(self.out / "scarlet.glb", load_textures=False))
