"""Data-free checks for curriculum pairing, aggregate accounting and the chart."""

import json
import unittest
import xml.etree.ElementTree as ET

from tools import plot, study
from tools.curriculum import paired_order


def prompt(i, source, batch=1, missing=False):
    return dict(qid=i, question=f"synthetic {i}", answer="None" if missing else "1",
                sources=[source], batch=batch)


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(study.SUMMARY.read_bytes())

    def test_pair_requires_both_types_from_same_source(self):
        a, b = prompt(1, "x"), prompt(2, "x", missing=True)
        self.assertEqual(study.paired_sources([a, b]), {"x"})
        for other in [prompt(3, "y", missing=True), prompt(4, "x"),
                      prompt(5, "x", 141, True), prompt(6, "x", 0, True)]:
            self.assertFalse(study.paired_sources([a, other]))

    def test_scheduled_does_not_imply_same_update(self):
        # Two groups will always land in different updates when alternating.
        a, b = prompt(1, "x"), prompt(2, "x", missing=True)
        self.assertEqual(study.exposure([a, b], [a], 4, 1), ({"x"}, set(), set()))
        self.assertEqual(study.exposure([a, b], [a, b], 4, 1), ({"x"}, {"x"}, set()))
        with self.assertRaises(ValueError):
            study.exposure([a], [a, b], 4, 1)

    def test_curriculum_allows_permutation_only(self):
        a, b = prompt(1, "x"), prompt(2, "y")
        r, s = prompt(3, "z", 0), prompt(4, "w", 0)
        original = [a, b, r, s]
        study.same_curriculum(original, [b, a, r, s])
        for changed in ([a, a, r, s], [a, b, s, r], [a, dict(b, answer="2"), r, s]):
            with self.assertRaises(ValueError):
                study.same_curriculum(original, changed)

    def test_pairing_moves_only_compatible_numeric_slots(self):
        rows = [prompt(1, "a", missing=True), prompt(2, "b"), prompt(3, "a", 3),
                prompt(4, "c", 3), prompt(5, "x", 141), prompt(6, "x", 0)]
        for row, subject in zip(rows, ["hats", "trips", "ink", "cars", "toys", "cash"]):
            row["question"] = "How many " + subject + "?"
        frozen = {i: {"hits": [1, 3], "tokens": 100} for i in range(1, 5)}
        history = {k: {i: [2] for i in frozen} for k in ("F", "B")}
        self.assertEqual(paired_order(rows, frozen, history), ([1, 3, 2, 4, 5, 6], 1))
        # The only interchangeable slot now requires a different answer format.
        rows[1]["answer"] = "2.5"
        self.assertEqual(paired_order(rows, frozen, history), ([1, 2, 3, 4, 5, 6], 0))

    def test_reference_results(self):
        result = study.summarize(self.report)
        self.assertEqual(result["answers"], 21432)
        self.assertEqual(result["mixed"], 1881)
        self.assertEqual(result["update_tokens"], 2719061)
        self.assertEqual(result["net_correct"], [5, 10])
        self.assertEqual(result["seed_deltas_pp"], [-3.0, 1.9, -2.1])
        self.assertEqual(result["mean_delta_pp"], -1.07)
        self.assertEqual(result["refill_rounds"], 22)

    def test_modified_totals_or_missing_history_are_detected(self):
        self.report["comparisons"]["1000"]["gained"] += 1
        with self.assertRaisesRegex(ValueError, "paired score"):
            study.summarize(self.report)
        self.report["rounds"].pop()
        with self.assertRaisesRegex(ValueError, "round order"):
            study.summarize(self.report)

    def test_chart_is_current(self):
        svg = plot.render(self.report)
        ET.fromstring(svg)
        self.assertEqual(plot.OUTPUT.read_text(encoding="utf8"), svg)
