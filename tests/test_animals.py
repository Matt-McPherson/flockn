"""Exercise the installed animal CLI, including solver isolation and rig reuse."""

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from studies import EXPECTED, check

from flockn.animals import STUDIES
from flockn.cli import main
from flockn.gltf_io import Model


class AnimalTests(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(STUDIES.keys(), EXPECTED.keys())
        self.assertEqual(len({p.label for p in STUDIES.values()}), len(STUDIES))
        for name, profile in STUDIES.items():
            if profile.folder != "dragon":
                import flockn.animals

                folder = Path(flockn.animals.__file__).parent / profile.folder
                self.assertTrue((folder / "build.py").is_file(), name)

    def test_offline_pairs(self):
        with TemporaryDirectory() as tmp, patch("shutil.which", return_value=None):
            for name in ("wolf", "dog", "spider"):
                with self.subTest(name=name):
                    out = Path(tmp) / (name + " pair")
                    main([name, "-o", str(out)])
                    check(name, out)

    def test_dragon_master_without_node(self):
        with TemporaryDirectory() as tmp, patch("shutil.which", return_value=None):
            main(["emberling", "-o", tmp])
            dragon = Model(Path(tmp) / "Emberling.glb", load_textures=False)
            self.assertEqual((dragon.faces, len(dragon.bones)), (43762, 42))
            self.assertEqual(set(dragon.clips()), {"Curious", "Chirp", "Fly", "Glide"})
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["emberling", "--detail", "both", "-o", tmp])

    def test_unsupported_options(self):
        for args in (
            ["wolf", "--detail", "both"],
            ["dog", "--maps"],
            ["spider", "--color", "green"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(args)
