"""Small offline checks for sampling, splitting, advantages and length shaping."""

import statistics
import unittest
from unittest.mock import patch

from f160 import problem as p
from f160.util import CFG, DATA


def group(i, hits=1):
    return {
        "id": i,
        "prompt": [i],
        "answers": [
            {"ok": n < hits, "score": 1 if n < hits else -1, "tokens": [n]} for n in range(4)
        ],
    }


class PolicyTest(unittest.TestCase):
    def test_mixed_only(self):
        self.assertEqual(
            [p.eligible(group(0, n)) for n in range(5)], [False, True, True, True, False]
        )

    def test_updates_do_not_split_a_group(self):
        rs = [group(i, 1 + i % 3) for i in range(21)] + [group(100, 0), group(101, 4)]
        splits = p.prepare_groups(rs, 45)
        self.assertEqual(splits, p.prepare_groups(rs, 45))
        self.assertEqual(list(map(len, splits)), [44, 40])
        groups = [{row[0][0] for row in batch} for batch in splits]
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual(groups[0] | groups[1], set(range(21)))
        for part in splits:
            for i in range(0, len(part), 4):
                advantages = [r[-1] for r in part[i : i + 4]]
                self.assertAlmostEqual(sum(advantages), 0)
                self.assertAlmostEqual(statistics.stdev(advantages), 1, places=5)

    def test_refill_rejects_duplicate_source(self):
        cfg = {**CFG, "main": 14, "reserve": 36}
        rows = [
            dict(id=i, question=str(i), sources=[i], batch=1 if i < 14 else 0) for i in range(50)
        ]
        rows[14]["sources"] = [0]
        rows[15]["question"] = "1"
        rows[17]["sources"] = [16]
        records = [group(i) for i in range(14)]
        with patch.dict(p.CFG, cfg):
            extra, cursor = p.replenish(rows, records, 0)
            self.assertEqual(len(extra), 18)
            self.assertEqual(cursor, 21)
            self.assertFalse({r["id"] for r in extra} & {14, 15, 17})
            more = [group(r["id"]) for r in extra]
            self.assertEqual(p.replenish(rows, records + more, cursor), ([], cursor))

    @patch("f160.problem.first_loop", return_value=None)
    @patch("f160.problem.reward", return_value=1.0)
    def test_penalty_does_not_change_correctness(self, *_):
        for n, expected in [(100, 1.0), (1536, 1.0), (1792, 0.5), (2048, 0.0)]:
            judged = p.judge("", "", "", list(range(n)))
            self.assertTrue(judged["ok"])
            self.assertEqual(judged["score"], expected)

    @unittest.skipUnless((DATA / "scorer/evaluate.py").is_file(), "requires the private scorer")
    def test_external_grading(self):
        self.assertTrue(p.judge(r"\boxed{0.5}", "stop", "1/2", [1, 2])["ok"])
        self.assertFalse(p.judge(r"\boxed{5}", "length", "5", [1, 2])["ok"])
        self.assertFalse(p.judge(r"\boxed{5}\boxed{5}", "stop", "5", [1, 2])["ok"])
        self.assertTrue(p.judge(r"\boxed{None}", "stop", "None", [1, 2])["ok"])
