"""Run the frozen paired CORD-v2 validation experiment from validation_protocol.md."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import reproduce as ref
from download import DATA_URL, SHARDS, fetch, verify
from utils import get_gt_total, evaluate_metrics, normalize_amount_str

HERE = Path(__file__).resolve().parent
SHARD = "validation-00000-of-00001-cc3c5779fe22e8ca.parquet"
SHA256 = "0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15"
FIELDS = [
    "receipt",
    "status",
    "pixel_sha256",
    "ground_truth",
    "candidate_count",
    "baseline",
    "same_row_override",
    "after",
    "baseline_exact",
    "after_exact",
]


def pixel_key(image):
    rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def summarize(rows):
    counts = Counter()
    ids, pixels = set(), set()
    for row in rows:
        assert row["receipt"] not in ids
        ids.add(row["receipt"])
        status = row["status"]
        assert status in (
            "scored",
            "previously_seen_pixels",
            "duplicate_validation_pixels",
            "missing_total",
        )
        counts[status] += 1
        if status != "scored":
            continue
        assert row["pixel_sha256"] not in pixels
        pixels.add(row["pixel_sha256"])
        truth = normalize_amount_str(row["ground_truth"])
        assert truth
        baseline, after = (int(row[k]) for k in ("baseline_exact", "after_exact"))
        assert row["after"] == (row["same_row_override"] or row["baseline"])
        assert baseline == (normalize_amount_str(row["baseline"]) == truth)
        assert after == (normalize_amount_str(row["after"]) == truth)
        counts["baseline_correct"] += baseline
        counts["after_correct"] += after
        counts["fixed"] += after > baseline
        counts["regressed"] += after < baseline
        counts["both_correct"] += bool(baseline and after)
        counts["both_wrong"] += not (baseline or after)
    return dict(total_rows=len(ids), **counts)


def run():
    import pyarrow.parquet as pq
    from PIL import Image
    from features import extract_with_layout
    from models import predict_mlp

    val = ref.W / "cord-validation" / SHARD
    fetch(val, DATA_URL + SHARD, SHA256)
    seen = set()
    for name, checksum in SHARDS.items():
        path = ref.DATA / name
        verify(path, checksum)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1, columns=["image"], use_threads=False
        ):
            encoded = batch.to_pylist()[0]["image"]["bytes"]
            with Image.open(io.BytesIO(encoded)) as im:
                seen.add(pixel_key(im))
    mlp, _, device, scanned, used, nc = ref.fit_rankers()
    assert (scanned, used, nc) == (800, 677, 5282)
    with (HERE / "predictions.csv").open(newline="") as fp:
        old_rows = list(csv.DictReader(fp))
    assert len(old_rows) == 95
    for r in old_rows:
        shard, i = r["receipt"].split("/")
        cached = json.loads((ref.RUN / f"{shard}_{int(i):03}.json").read_text())
        assert (predict_mlp(cached["candidates"], mlp, device) or "") == r[
            "mlp_prediction"
        ]
    print("Reproduced all 95 published baseline predictions.", flush=True)

    ocr = ref.make_ocr()
    new_pixels, records = set(), []
    for i, batch in enumerate(
        pq.ParquetFile(val).iter_batches(batch_size=1, use_threads=False)
    ):
        row = batch.to_pylist()[0]
        with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
            key = pixel_key(image)
            truth = get_gt_total(row)
            reason = (
                "previously_seen_pixels"
                if key in seen
                else "duplicate_validation_pixels"
                if key in new_pixels
                else "missing_total"
                if not truth
                else "scored"
            )
            new_pixels.add(key)
            item = dict.fromkeys(FIELDS, "")
            item.update(
                receipt=f"{val.stem}/{i}",
                status=reason,
                pixel_sha256=key,
                ground_truth=truth or "",
            )
            if reason == "scored":
                cands, override = extract_with_layout(image, ocr)
                baseline = predict_mlp(cands, mlp, device)
                after = override if override is not None else baseline
                item.update(
                    candidate_count=len(cands),
                    baseline=baseline or "",
                    same_row_override=override or "",
                    after=after or "",
                    baseline_exact=int(
                        evaluate_metrics([truth], [baseline])["strict_em"]
                    ),
                    after_exact=int(evaluate_metrics([truth], [after])["strict_em"]),
                )
            records.append(item)
    result = summarize(records)
    out = ref.W / "validation-run"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", type=Path, metavar="CSV", help="Only recount a prediction ledger."
    )
    args = parser.parse_args()
    if args.verify:
        with args.verify.open(newline="") as fp:
            print(json.dumps(summarize(csv.DictReader(fp)), indent=2))
    else:
        run()
