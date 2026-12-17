import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from classify import Classifier, DEFAULT_MODEL
from dataset import CLASSES
from vision import describe

ROOT = Path(__file__).resolve().parent.parent


class ClassifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Classifier(DEFAULT_MODEL)

    def test_model_exposes_exactly_the_12_fruits(self):
        self.assertEqual(set(self.model.labels), set(CLASSES))
        self.assertEqual(len(self.model.labels), 12)

    def test_feature_vector_matches_model(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "forma.png"
            im = Image.new("RGB", (120, 100), "white")
            ImageDraw.Draw(im).ellipse((25, 30, 92, 81), fill="red")
            im.save(path)
            vector = describe(path)
        self.assertEqual(vector.shape, self.model.mean.shape)
        scores = self.model.scores(vector)
        self.assertEqual(scores.shape, (12,))
        np.testing.assert_allclose(scores.sum(), 1, atol=1e-6)

    def test_invalid_file_reports_cli_error(self):
        result = subprocess.run(
            [sys.executable, "classify.py", "--json", "arquivo-inexistente.jpg"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            env=os.environ | {"PYTHONUTF8": "1"},
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("erro", json.loads(result.stdout)[0])

    def test_batch_classifies_the_12_sample_photos(self):
        expected = json.loads((ROOT / "examples" / "labels.json").read_text(encoding="utf-8"))
        self.assertEqual(len(expected), 12)
        result = subprocess.run(
            [sys.executable, "classify.py", "--json", "--top", "1", "examples"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
            env=os.environ | {"PYTHONUTF8": "1"},
        )
        actual = {
            Path(item["imagem"]).name: item["predicoes"][0]["fruta"]
            for item in json.loads(result.stdout)
        }
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
