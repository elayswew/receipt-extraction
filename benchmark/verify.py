"""Recount exact matches from the saved amount strings. No third-party dependencies."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import normalize_amount_str

PUBLISHED = Path(__file__).with_name("predictions.csv")


def rows_by_id(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["receipt"]: row for row in csv.DictReader(stream)}


def recount(path):
    seen = set()
    totals = {"logistic": 0, "mlp": 0}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            receipt = row["receipt"]
            truth = normalize_amount_str(row["ground_truth"])
            if not truth or not receipt or receipt in seen:
                raise ValueError(
                    f"Missing total, missing ID, or duplicate ID: {receipt!r}"
                )
            seen.add(receipt)
            for model in totals:
                prediction = normalize_amount_str(row[f"{model}_prediction"])
                correct = int(prediction == truth)
                if row[f"{model}_exact"] != str(correct):
                    raise ValueError(
                        f"{receipt}: inconsistent {model} exact-match flag"
                    )
                totals[model] += correct
    if not seen:
        raise ValueError("No scored receipts")
    return len(seen), totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=PUBLISHED)
    parser.add_argument(
        "--compare-published",
        action="store_true",
        help="Also compare every CSV field by receipt ID against the published run.",
    )
    args = parser.parse_args()
    n, hits = recount(args.csv)
    for key, label in [("logistic", "Logistic regression"), ("mlp", "MLP")]:
        print(f"{label}: {hits[key]}/{n} ({hits[key] / n:.1%})")
    if args.csv.resolve() == PUBLISHED and (n, hits) != (
        95,
        {"logistic": 43, "mlp": 66},
    ):
        sys.exit("The published CSV totals differ from the README.")
    if args.compare_published:
        actual, published = rows_by_id(args.csv), rows_by_id(PUBLISHED)
        differences = sorted(
            key
            for key in actual.keys() | published.keys()
            if actual.get(key) != published.get(key)
        )
        if differences:
            sys.exit("Rows differ for receipt IDs: " + ", ".join(differences))
        print(f"All {n} receipt rows match the published CSV.")
