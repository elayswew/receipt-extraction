"""Conservative layout override for the neural ranker's selected amount."""
import re

from utils import normalize_amount_str

LABELS = {"grand total", "amount due", "total due", "total", "total bayar", "total pembayaran"}
AMOUNT_LINE = re.compile(r"\s*(?:rp\.?\s*)?[+-]?\d[\d.,]*\s*", re.I)


def _bbox(coords):
    xs, ys = zip(*coords)
    return min(xs), min(ys), max(xs), max(ys)


def match_same_row(lines, candidates, line_ids, width):
    """Return an existing candidate string, or None to keep the MLP prediction."""
    boxes = [_bbox(coords) for coords, _ in lines]
    texts = [str(text) for _, (text, _) in lines]
    options = []
    for j, text in enumerate(texts):
        label = " ".join(re.sub("[^a-z ]", " ", text.lower()).split())
        if label not in LABELS:
            continue
        _, top, right, bottom = boxes[j]
        matches = []
        for candidate, idx in zip(candidates, line_ids, strict=True):
            if idx == j or not AMOUNT_LINE.fullmatch(texts[idx]):
                continue
            left, y1, _, y2 = boxes[idx]
            overlap = max(0, min(bottom, y2) - max(top, y1))
            if left >= right - 0.01 * width and overlap >= 0.5 * max(1, min(bottom-top, y2-y1)):
                matches.append(candidate["amount_str"])
        if len(matches) == 1:
            options.append((label != "total", matches[0]))
    if options:
        priority = max(level for level, _ in options)
        choices = [amount for level, amount in options if level == priority]
        if len({normalize_amount_str(amount) for amount in choices}) == 1:
            return choices[0]
    return None
