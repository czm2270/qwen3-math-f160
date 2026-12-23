import unittest

from f160.util import DATA, MANIFEST
from tools.prepare_data import build, mask, norm, paths


class Inputs(unittest.TestCase):
    def test_filters(self):
        self.assertEqual(norm(" A   B \nC "), "a b c")
        self.assertEqual(mask("Var 30 AT 4.50"), "var # at #.#")

    @unittest.skipUnless((DATA / "filters/reserved.json").is_file(), "requires original inputs")
    def test_schedule(self):
        raw, stats = build(paths(DATA))
        self.assertEqual(stats["sha256"], MANIFEST["assets"]["train.jsonl"])
        self.assertEqual(raw, (DATA / "train.jsonl").read_bytes())
