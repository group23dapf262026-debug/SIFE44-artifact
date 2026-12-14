# Release scope

This repository is a standalone public snapshot of the seven-model aggregate evidence used in the manuscript.

## Code and evidence

- The MIT grant applies to the original SIFE44 feature code in sife20/features.py and its test code in tests/test_features.py. The synthetic test fixture is included in assets/.
- The analysis scripts aggregate saved outputs, calculate paired test statistics and Holm adjustments, and redraw the statistical panels. The source of the Phish and Ponzi benchmarks and the upstream reference implementation is [Meta-IFD](https://github.com/GISec-Team/Meta-IFD).
- The inputs in evidence/ consist of aggregate metrics indexed by dataset, classifier, input configuration, partition seed, or training seed. In addition, matching diagnostics record aggregate balance and coverage. There are no account addresses, participant-level rows, or stored model scores.
- In results/, the ranking tables include all four original Ponzi Pure36-only rows. These rows extend the appendix-style CSVs and leave the manuscript's X14 and X14 + SIFE44 values intact.
- Ponzi low-FPR recall win, tie, and loss counts compare integer true-positive totals within each partition. The five PDFs in figures/camera_ready/ are the exact manuscript exports. The draw.io files provide editable versions. The redraw script reconstructs the statistical plots from the ledger with its own layout. The statistical plot ledger captures the plotted values independently of the renderer.

## Meaning of reproduction

The checks verify aggregate computations and statistical plots from the provided evidence. Neural or tabular retraining, building matched subsets from account records, and recalculating account-level metrics require separate upstream inputs. Matching in the study reuses frozen predictions and compares models on fixed subsets. The low-FPR recall diagnostic uses ranked TEST scores.
