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
five had no total to score against. All 95 labeled receipts counted, including any
for which OCR missed the correct amount.

**What counted as correct?** Each ranker returned at most one amount per receipt.
Its prediction and the labeled total had to match exactly after the repository's
[amount-string normalization](utils.py). A missing prediction counted as incorrect.

**Run details.** This was one CPU run with random seed 42, using PaddleOCR 2.7.3
with ONNX Runtime. Both rankers trained on the same 5,282 amount candidates from
677 training receipts. Donut and EasyOCR were outside the scope of this comparison.
See the [evaluated code revision](https://github.com/elayswew/receipt-extraction/tree/0d1b2880a806b90930cd7957fa8f924d42bc50dc)
and the [CORD-v2 data revision](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data).

## Run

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
| `main.py` | End-to-end training, evaluation, three-model comparison |

## Limitations & Future Work

- A ranker can only choose amounts that OCR captured. Even when the total is present,
  a subtotal, cash payment or change amount can outrank it.
- Future: layout-aware models (GNN over text boxes), locale-aware number normalization,
  and a confidence-threshold router for human-in-the-loop deployment.
