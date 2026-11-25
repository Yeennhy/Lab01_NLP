import tempfile
import unittest
from pathlib import Path

from oprb.data import metadata, read_reference
from oprb.metrics import score
from oprb.report import build_tables


class ProtocolTests(unittest.TestCase):
    def test_actual_and_documented_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.txt"
            path.write_text("In\t233\t164\t248\t180\t0\t0\t0\tfont\tparagraph\n"
                            "the\t1\t2\t3\t4\t5\t6\t7\t8\tfont\tparagraph\n", encoding="utf-8")
            self.assertEqual(read_reference(path), "In the")

    def test_density_metadata(self):
        self.assertEqual(metadata("White_Burnt__0p5pct__123.tar_abc"), ("White_Burnt", 0.5))
        self.assertEqual(metadata("Sim__11.tar_1701__title_6_ori"), ("Sim", None))
        self.assertEqual(metadata("Through_Stamp__111.tar_1409.0075"), ("Through_Stamp", None))
        with self.assertRaises(ValueError):
            metadata("Black_Ink__not_a_density__other")

    def test_bag_of_words_and_edit_rates(self):
        values = score("Ａ a b", "a b b b")
        self.assertAlmostEqual(values["precision"], 0.5)
        self.assertAlmostEqual(values["recall"], 2 / 3)
        self.assertAlmostEqual(values["f1"], 4 / 7)
        self.assertAlmostEqual(values["wer"], 2 / 3)
        self.assertEqual(score("a b", "")["wer"], 1)

    def test_common_success_keeps_matched_pages(self):
        keys = ["text/Black_Ink__1p0pct__x", "nontext/Through_Stamp__123.tar_y"]
        configs = {model: {"page_ids": keys} for model in ("a", "b")}
        ok = {"sample_id": keys[0], "region": "text", "occlusion_type": "Black_Ink", "density_pct": 1.0,
              "status": "ok", "inference_sec": 1, **score("a", "a")}
        results = {"a": {keys[0]: ok}, "b": {keys[0]: ok, keys[1]: {"sample_id": keys[1], "status": "error",
                   "region": "nontext", "occlusion_type": "Through_Stamp", "density_pct": None}}}
        _, tables = build_tables(configs, results)
        self.assertEqual([row["successful"] for row in tables["overall"] if row["scope"] == "common_success"], [1, 1])
        self.assertEqual([row["pending"] for row in tables["overall"] if row["scope"] == "all_selected"], [1, 0])


if __name__ == "__main__":
    unittest.main()
