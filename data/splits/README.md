# Archived Initial-Submission Splits (`v1.0`)

This directory preserves the 9 train/val/test JSON manifests from the initial submission (`v1.0`) for traceability.

For the **revised IEEE SPL manuscript (`v2.0`)**, please use `data/splits_r1/`:
- `data/splits_r1/train_r1.json.gz` and `train_r1_stats.npz`: 2,383 pure low-light training pairs (175,550 candidates; non-LLIE `mip-NeRF-360` removed).
- `data/splits_r1/eval_pools/` and `eval_stats/`: all 18 disjoint LLIE evaluation pools (6 datasets, 674 images, 147,202 candidates; `lolv2_real_test.json` removed due to 86/100 overlap with LOL-v1 training, and `test_mip360.json` removed as non-LLIE global tone curves).
- No validation split (`val.json`) is used for early stopping in `v2.0`; all revised models are evaluated at the last epoch.
