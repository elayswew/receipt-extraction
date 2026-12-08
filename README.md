# 🧾 AutoDoc — Receipt Total Extraction (PaddleOCR + MLP Ranker)

A lightweight, modular alternative to end-to-end document transformers (e.g. Donut)
for extracting the **Grand Total** from receipt images. PaddleOCR generates numeric
candidates; a small MLP ranks them using an engineered feature vector that combines
semantic, numeric, and geometric signals.

Built and evaluated on the [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) dataset.

## Why this approach

The pipeline separates reading a receipt from choosing its grand total. This makes it
possible to inspect each mistake. Did OCR miss the amount, or did the ranker select a
subtotal or change amount that was also on the receipt?

## Pipeline

1. **PaddleOCR** detects text and numbers on the receipt
2. **Regex** isolates numeric candidates (potential totals)
3. Each candidate gets a feature vector capturing:
   - **Numeric:** log-amount, decimal format, digit length
   - **Semantic:** "total" keyword, negative keyword (tax/change/subtotal)
   - **Geometric:** x/y position, distance to the nearest "total" label
4. An **MLP ranker** scores candidates; the highest score is the predicted total

## Same-row rule on unseen validation receipts

We froze the [matching rule](same_row.py) and [evaluation protocol](benchmark/validation_protocol.md)
before scoring the official [CORD-v2 validation split](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data).
Earlier experiments used training and test receipts. Both methods below use the same
seed-42 neural ranker, a single OCR pass per image and the original strict total-string metric.

| Method | Correct totals | Strict exact match |
|---|---:|---:|
| Original MLP | 72/98 | 73.5% |
| Same MLP with same-row matching | 75/98 | 76.5% |

Of 100 validation receipts, 2 had no labeled total after duplicate screening.
We excluded 0 exact pixel duplicates of train/test images and
0 duplicates within validation. All 98 remaining receipts counted.
The rule fixed **6** predictions and turned **3** correct predictions into errors.
Both versions were correct on 69 and both were wrong on 20.
These figures describe a separate batch from the 95 previously scored test receipts.

The rule looks for one numeric candidate to the right of a recognized total label.
Their boxes must overlap vertically by at least half the height of the shorter box.
Specific phrases such as `GRAND TOTAL` take priority over `TOTAL`. When there is no
unique match or equally specific labels disagree, the MLP supplies the prediction.

To check all decisions in the [per-receipt ledger](benchmark/validation_predictions.csv)
with Python 3.11 and no third-party packages:

```bash
python3 benchmark/validation.py --verify benchmark/validation_predictions.csv
```

To rerun from images, follow [the benchmark setup](#reproduce-the-two-ranker-benchmark)
through the `extract` step, then run `python benchmark/validation.py`. It downloads
the pinned validation shard, checks image hashes, reproduces all 95 published MLP
predictions and writes fresh results to `.benchmark-work/validation-run/predictions.csv`.

## Results on held-out CORD-v2 receipts

The three-layer neural network selected the correct total on **66 of 95 receipts (69.5%)**.
Logistic regression selected it on **43 of 95 (45.3%)**. Both rankers saw the same
PaddleOCR candidates for each receipt. The neural network got **23 more receipts** right.

| Ranker | Correct totals | Receipts scored | Strict exact match |
|---|---:|---:|---:|
| Logistic regression | 43 | 95 | 45.3% |
| Three-layer neural network (MLP) | 66 | 95 | 69.5% |

**Why 95 receipts?** The official test split contains 100 receipts. The repository's
parser found a labeled grand total (`gt_parse.total.total_price`) on 95. The other
five had no total to score against (zero-based test rows 9, 37, 39, 57, and 76).
All 95 labeled receipts counted, including any
for which OCR missed the correct amount.

**What counted as correct?** Each ranker returned at most one amount per receipt.
Its prediction and the labeled total had to match exactly after the repository's
[amount-string normalization](utils.py). A missing prediction counted as incorrect.

**Run details.** This was one CPU run with random seed 42, using PaddleOCR 2.7.3
with ONNX Runtime. Both rankers trained on the same 5,282 amount candidates from
677 training receipts. Donut and EasyOCR were outside the scope of this comparison.
See the [evaluated code revision](https://github.com/elayswew/receipt-extraction/tree/0d1b2880a806b90930cd7957fa8f924d42bc50dc)
and the [CORD-v2 data revision](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data).

### Where the 29 neural ranker errors occurred

The neural pipeline returned an incorrect total on 29 of the 95 scored receipts.
For each miss, we checked whether any OCR candidate matched the labeled total
under the same amount-string normalization used for scoring.

| What happened | Receipts | What the ranker could do |
|---|---:|---|
| The OCR candidates did not contain the correct total. | 14 | No choice from the candidate list could produce an exact match. |
| The OCR candidates contained the correct total, but the neural ranker selected a different amount. | 15 | Choosing a different candidate could have recovered the total. |

The correct total appeared among the candidates on **81/95 receipts (85.3%)**.
The neural ranker chose it on **66/81 (81.5%)** of those receipts, giving **66/95
(69.5%)** end to end. Candidate generation includes OCR and numeric parsing, so
the 14 misses alone do not identify which step lost the amount.

<details>
<summary>Inspect the 29 receipts by test-set row</summary>

These zero-based row numbers are the suffixes of the receipt IDs in the
[prediction CSV](benchmark/predictions.csv). After running the benchmark below,
the corresponding `test-*.json` files in `.benchmark-work/receipt-run/` contain
the original candidate strings (`candidates[].amount_str`) and labeled totals (`gt`).

- Correct total absent from candidates (14): 14, 17, 20, 24, 30, 31, 35, 40, 45, 59, 74, 75, 83, 89.
- Correct total available but ranked incorrectly (15): 4, 13, 19, 21, 29, 55, 56, 64, 69, 70, 71, 72, 85, 91, 92.

</details>

## Verify the published counts

From a clone of this repository, run the following command with Python 3.11.
It needs no extra packages, model weights, or receipt images.

```bash
python3 benchmark/verify.py
```

```text
Logistic regression: 43/95 (45.3%)
MLP: 66/95 (69.5%)
```

The [per-receipt CSV](benchmark/predictions.csv) contains one row per labeled
test receipt. The ID gives the test shard and its zero-based row index. The
[verifier](benchmark/verify.py) recomputes each match from the ground truth and
both predicted amounts, checks the saved flags, and counts unique receipt IDs.
A blank prediction counts as a miss.

## Reproduce the two-ranker benchmark

Run these commands from the repository root in a clean environment. The recorded
run used Python 3.11.5 on macOS arm64. The download is about 2.1 GB, plus Python
dependencies. No API key or GPU is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/requirements.txt
python benchmark/download.py
python benchmark/reproduce.py extract
python benchmark/reproduce.py score
python benchmark/verify.py .benchmark-work/receipt-run/predictions.csv --compare-published
```

The [downloader](benchmark/download.py) checks SHA-256 hashes for the exact
dataset shards and model files. The [benchmark driver](benchmark/reproduce.py)
extracts the OCR candidates once, trains both rankers on the same examples,
and writes fresh predictions and a results summary under
`.benchmark-work/receipt-run/`. The committed CSV stays unchanged. Seed 42
is fixed. The last command compares every CSV field by receipt ID and reports
any differences. Refitting on different hardware or library versions can change predictions.

## Run the original experiment with Donut

```bash
pip install -r requirements.txt
python main.py
```

The command above runs the full experiment, including Donut. A GPU is recommended
for that workflow. The two-ranker benchmark above used the repository's feature,
ranking and scoring functions with a CPU/ONNX driver.

## Project Structure

| File | Purpose |
|------|---------|
| `utils.py` | Amount parsing, numeric conversion, evaluation metrics |
| `features.py` | PaddleOCR candidate extraction + feature engineering |
| `models.py` | MLP ranker, logistic baseline, Donut predictor |
| `same_row.py` | Match total labels to amount boxes, with an MLP fallback |
| `main.py` | End-to-end experiment including the original and layout-assisted rankers |

## Limitations & Future Work

- A ranker can only choose amounts that OCR captured. Even when the total is present,
  a subtotal, cash payment or change amount can outrank it.
- Future: layout-aware models (GNN over text boxes), locale-aware number normalization,
  and a confidence-threshold router for human-in-the-loop deployment.
