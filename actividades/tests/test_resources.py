import sys
from pathlib import Path
import unittest
import io
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from resources import model_bytes, retie_resources, lexical_search, NAMES
class ArchiveTests(unittest.TestCase):
    def test_models(self):
        for name in NAMES:
            with zipfile.ZipFile(io.BytesIO(model_bytes(name))) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("config.json",z.namelist())
                self.assertIn("model.weights.h5",z.namelist())
    def test_retie(self):
        chunks,matrix,info,skill,pdf=retie_resources()
        self.assertEqual(matrix.shape,(165,768))
        self.assertEqual(len(chunks),165)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertTrue(skill.strip())
        self.assertTrue(lexical_search("instalaciones eléctricas",chunks))
