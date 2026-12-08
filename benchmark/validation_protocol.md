# Paired evaluation on previously unused CORD-v2 validation receipts

Freeze the same-row rule before opening validation examples or scoring their labels.
Use the full official validation split at dataset revision 7f0115a4b758a71d6473b8d085751692da2fef98.
Exclude exact pixel duplicates of training/test or earlier validation receipts, and
receipts missing a labeled total under the original parser. Account for every row.
Train the original MLP with seed 42 on the same training candidates as the published
benchmark. Check its predictions on the old test split before evaluating validation.
Run OCR once per new receipt. Compare the same MLP with and without the fixed override.
Use the original strict amount-string exact match, with empty predictions counted
as misses. Report both counts and the number of fixes and regressions. Do not tune
on the validation results or combine this batch with development receipts.
