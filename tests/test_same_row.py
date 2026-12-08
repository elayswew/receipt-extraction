import unittest
from same_row import match_same_row


def line(text, x, y, width=25, height=10):
    return [
        [(x, y), (x + width, y), (x + width, y + height), (x, y + height)],
        (text, 1.0),
    ]


def match(lines, candidates):
    return match_same_row(
        lines,
        [{"amount_str": amount} for _, amount in candidates],
        [idx for idx, _ in candidates],
        width=300,
    )


class SameRowTests(unittest.TestCase):
    def test_total_with_currency(self):
        lines = [line("***TOTAL", 0, 20), line("Rp. 40,000", 80, 25)]
        self.assertEqual(match(lines, [(1, "40,000")]), "40,000")

    def test_cash_and_subtotal_not_labels(self):
        for label in ("CASH", "subtotal", "total items"):
            self.assertIsNone(
                match([line(label, 0, 0), line("21", 70, 0)], [(1, "21")])
            )

    def test_wrong_row_or_side(self):
        for x, y in [(60, 26), (0, 20)]:
            self.assertIsNone(
                match([line("total", 20, 20), line("90", x, y)], [(1, "90")])
            )

    def test_ambiguity_keeps_baseline(self):
        lines = [line("total", 0, 0), line("11", 50, 0), line("12", 90, 0)]
        self.assertIsNone(match(lines, [(1, "11"), (2, "12")]))

    def test_conflicting_labels_and_priority(self):
        lines = [
            line("total", 0, 0),
            line("11", 50, 0),
            line("total", 0, 30),
            line("12", 50, 30),
        ]
        self.assertIsNone(match(lines, [(1, "11"), (3, "12")]))
        lines[2] = line("grand total", 0, 30)
        self.assertEqual(match(lines, [(1, "11"), (3, "12")]), "12")

    def test_noise_and_empty(self):
        self.assertIsNone(match([], []))
        self.assertIsNone(
            match([line("total", 0, 0), line("Qty=22", 60, 0)], [(1, "22")])
        )
