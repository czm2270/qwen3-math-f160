import unittest

from tools.compare import paired


def row(key, correct, pred_none):
    return dict(
        question=key, answer="None" if key == "b" else "2", correct=correct, pred_is_none=pred_none
    )


class ComparisonTests(unittest.TestCase):
    def test_balance(self):
        x = paired(
            [row("a", True, False), row("b", False, False)],
            [row("a", False, True), row("b", True, True)],
        )
        self.assertEqual((x["gained"], x["lost"], x["net"]), (1, 1, 0))
        self.assertEqual(x["candidate"]["false_none"], 1)
        self.assertEqual(x["candidate"]["insufficient_correct"], 1)

    def test_order_and_types(self):
        with self.assertRaises(ValueError):
            paired([row("a", True, False)], [row("b", True, False)])
        with self.assertRaises(ValueError):
            paired([row("a", True, False)], [row("a", "false", False)])
