# Final delivery package

This directory contains the final report, presentation (editable PowerPoint and PDF), and 16:9 infographic (PNG, PDF and editable PowerPoint). The four evidence files retain the owner-reported local pipeline, notebook and local-only dashboard results and the published-versus-local model comparison. `SHA256SUMS.txt` records the exact delivered bytes.

The verified implementation is the core pipeline, 28 regression tests, 5 notebooks / 108 executed code cells, and 41,088 official forecast rows. HistGradientBoosting achieved R² 0.90672884 and RMSPE 18.6500084% on chronological development validation, not the unlabeled official test. The local-only dashboard passed nine automated page checks; it is deliberately not included in Git. Official team dashboard, manual usability, dataset redistribution rights and official submission remain separate responsibilities. The final CLI train/all dispatch was not exercised directly, but the underlying training function was verified.

This package is prepared for private repository delivery. Final branch publication is established by matching the remote commit/tree to the delivery candidate, not by this document alone.
