"""Paired CORD-v2 benchmark. See the repository README for the published run."""

import csv
import io
import json
import os
import random
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial

SRC = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("CORD_BENCH_DIR", SRC / ".benchmark-work")).resolve()
DATA = W / "cord-data"
RUN = W / "receipt-run"
sys.path.insert(0, str(SRC))
os.environ.setdefault("MPLCONFIGDIR", str(RUN / "mpl"))
os.environ.setdefault("PADDLE_HOME", str(RUN / "paddle"))
for envkey in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[envkey] = "1"


def make_ocr():
    import onnxruntime as ort
    from paddleocr import PaddleOCR

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    # PaddleOCR 2.7.3 does not expose ORT session options.
    ort.InferenceSession = partial(
        ort.InferenceSession, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    return PaddleOCR(
        lang="en",
        use_angle_cls=True,
        use_gpu=False,
        show_log=False,
        use_onnx=True,
        **{
            k + "_model_dir": str(W / "ocr-models" / (k + ".onnx"))
            for k in ("det", "rec", "cls")
        },
    )


def extract(path):
    import pyarrow.parquet as pq
    from PIL import Image
    from features import extract_candidates
    from utils import get_gt_total

    ocr = make_ocr()
    p = pq.ParquetFile(path)
    for i, batch in enumerate(p.iter_batches(batch_size=1, use_threads=False)):
        dest = RUN / f"{path.stem}_{i:03}.json"
        if dest.exists():
            continue
        row = batch.to_pylist()[0]
        gt = get_gt_total(row)
        candidates = (
            extract_candidates(Image.open(io.BytesIO(row["image"]["bytes"])), ocr)
            if gt
            else []
        )
        obj = {"id": f"{path.stem}/{i}", "gt": gt, "candidates": candidates}
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj))
        tmp.replace(dest)
        if i % 50 == 0:
            print(path.stem, i + 1, len(candidates), flush=True)
    print("DONE", path.stem, flush=True)


def fit_rankers():
    import numpy as np
    import torch
    from models import train_logistic, train_mlp
    from utils import amount_to_float

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dev = torch.device("cpu")
    X, y = [], []
    train_scanned = 0
    train_used = 0
    for path in sorted(RUN.glob("train-*.json")):
        if len(X) > 8000:
            break
        train_scanned += 1
        row = json.loads(path.read_text())
        gt = amount_to_float(row["gt"])
        if gt is None:
            continue
        cands = row["candidates"]
        labels = [
            1 if c["value"] and abs(c["value"] - gt) <= 0.01 * max(1, abs(gt)) else 0
            for c in cands
        ]
        if any(labels):
            train_used += 1
            X.extend(c["feats"] for c in cands)
            y.extend(labels)
    mlp = train_mlp(X, y, dev)
    lr = train_logistic(X, y)
    return mlp, lr, dev, train_scanned, train_used, len(X)


def score():
    from models import predict_logistic, predict_mlp
    from utils import evaluate_metrics
    import pyarrow.parquet as pq
    from importlib.metadata import version

    files = sorted(DATA.glob("*.parquet"))
    if len(files) != 5:
        raise ValueError(
            "Expected four training shards and one test shard. Run benchmark/download.py first."
        )
    for p in files:
        assert (
            len(list(RUN.glob(p.stem + "_*.json")))
            == pq.ParquetFile(p).metadata.num_rows
        )
    mlp, lr, dev, train_scanned, train_used, candidate_count = fit_rankers()
    records = []
    for path in sorted(RUN.glob("test-*.json")):
        row = json.loads(path.read_text())
        gt = row["gt"]
        if not gt:
            continue
        if len(records) >= 100:
            break
        candidates = row["candidates"]
        ls = predict_logistic(candidates, lr)
        ms = predict_mlp(candidates, mlp, dev)
        records.append(
            dict(
                receipt=row["id"],
                ground_truth=gt,
                candidate_count=len(candidates),
                logistic_prediction=ls,
                mlp_prediction=ms,
                logistic_exact=int(evaluate_metrics([gt], [ls])["strict_em"]),
                mlp_exact=int(evaluate_metrics([gt], [ms])["strict_em"]),
            )
        )
    n = len(records)
    assert n > 0
    counts = {
        model: sum(r[model + "_exact"] for r in records)
        for model in ("logistic", "mlp")
    }
    for model in ("logistic", "mlp"):
        m = evaluate_metrics(
            [r["ground_truth"] for r in records],
            [r[model + "_prediction"] for r in records],
        )
        assert m["n"] == n and abs(n * m["strict_em"] - counts[model]) < 1e-8
    with (RUN / "predictions.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    summary = dict(
        tested=n,
        correct=counts,
        seed=42,
        train_receipts_scanned=train_scanned,
        train_receipts_contributing=train_used,
        training_candidates=candidate_count,
        metric="receipt-level strict exact match after upstream amount-string normalization",
        dataset_commit="7f0115a4b758a71d6473b8d085751692da2fef98",
        source_commit="0d1b2880a806b90930cd7957fa8f924d42bc50dc",
        ocr="PaddleOCR 2.7.3 with ONNX Runtime CPU: English PP-OCRv3 detection, English PP-OCRv4 recognition, v2.0 orientation",
        versions={
            p: version(p)
            for p in (
                "torch",
                "paddleocr",
                "onnxruntime",
                "numpy",
                "scikit-learn",
                "pyarrow",
            )
        },
    )
    (RUN / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "score"))
    step = parser.parse_args().step
    RUN.mkdir(parents=True, exist_ok=True)
    if step == "extract":
        files = sorted(DATA.glob("*.parquet"))
        assert len(files) == 5
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(extract, files))
    elif step == "score":
        score()
