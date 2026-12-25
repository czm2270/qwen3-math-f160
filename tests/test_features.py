"""Standalone tests with synthetic fragments only. No dataset required."""
import json
import unittest

from tools.features import features


class StructureTests(unittest.TestCase):
    def test_numbers(self):
        for text, n in [("2,540.25 kg", 1), (".5 + 0.005", 2), ("twenty-five", 1),
                        ("one hundred and six", 1), ("2 3/4 kg", 1),
                        (r"\frac{3}{7} + 1/2", 2), ("2:35 pm", 1),
                        ("ratio 2:35", 2), ("4.1e-3", 1)]:
            with self.subTest(text=text):
                self.assertEqual(features(text)["numbers"], n)

    def test_mask(self):
        self.assertEqual(features("  TWENTY-four   kg ")["template"], features("10 kg")["template"])
        self.assertEqual(features("18.5% of $2,000")["template"], features("7% of $50")["template"])
        self.assertNotEqual(features("7 dollars")["template"], features("7 miles")["template"])
        self.assertEqual(features("⅓ × 2")["template"], features(r"\frac{3}{5} \times 6")["template"])

    def test_units_and_rates(self):
        for text in ["3.5km", "80 mph", "60 minutes", "$3 and $5", "₹40", "2:35 pm"]:
            self.assertTrue(features(text)["units"], text)
        for text in ["3 in a row", "$2+4$.", "ratio 2:35", "second place"]:
            self.assertFalse(features(text)["units"], text)
        for text in ["4 per 5", "half of 8", "18%", "5 out of 14", "3:7", "20% off"]:
            self.assertTrue(features(text)["rate"], text)
        for text in ["9:15 pm", "a perfect square", "percentagewise"]:
            self.assertFalse(features(text)["rate"], text)

    def test_goal_direction(self):
        for text in ["Find the initial value.", "After tax $6. What was the price before tax?",
                     "How many did X start with?", "18% of what number?"]:
            self.assertTrue(features(text)["reverse"], text)
        for text in ["Initial value 50. Find the new value.",
                     "What is the final value if the initial value is 50?"]:
            self.assertFalse(features(text)["reverse"], text)

    def test_distractor_clues(self):
        for text in ["Aged 8. 4 plus 3. What total?", "In 2024, 4 and 3. How many?",
                     "Irrelevant information."]:
            self.assertTrue(features(text)["distractor"], text)
        for text in ["In 2024, 4 and 3. What year?", "Aged 8. 4 plus 3. How old?",
                     "4 in 2023, 5 in 2024. What change?"]:
            self.assertFalse(features(text)["distractor"], text)

    def test_cost(self):
        for text, value in [("3 + 4", 1), ("5 x 3 + 2", 2), ("2+(4*6)-1", 3),
                            ("1/3 + 2/3", 1), ("9, 5, 3, 6, 4", 1),
                            ("3 at $5 each plus $1", 2), ("20 percent off $40", 2)]:
            with self.subTest(text=text):
                self.assertEqual(features(text)["steps"], value)
        self.assertEqual(features("+".join(["4"]*12))["steps"], 6)

    def test_contract(self):
        row = features("")
        self.assertEqual(row["numbers"], 0)
        self.assertEqual(json.loads(json.dumps(row)), row)
        self.assertEqual(features(""), row)
        for k in ("units", "reverse", "rate", "distractor"):
            self.assertIs(type(row[k]), bool)
        with self.assertRaises(TypeError):
            features(None)


if __name__ == "__main__":
    unittest.main()
