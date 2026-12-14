# SIFE44: Capturing Interaction Distributions for Ethereum Fraud Detection

Public reproducibility artifact for the SIFE44 manuscript. Authors are Duy Loi Duong, Thanh Dat Tran, Duy Luu Hoang, Minh Huy Tran, and Nhat-Tung Le (FPT University, Ho Chi Minh City, Vietnam).

SIFE44 computes 44 label-free descriptors of typed Ethereum account interactions. The Pure36 subset excludes eight intensity descriptors. The study evaluates **Meta-IFD, R-GCN, GAT, GraphSAGE, LightGBM, XGBoost, and Random Forest** on the Phish and Ponzi benchmarks.

![SIFE44 evaluation workflow](figures/pipeline.png)

## Files

| Path | Contents |
|---|---|
| [results/](results/) | Frozen seven-classifier tables for the released masks, Main, adapted UFE12 (Direct), Shuffle, group removal, and exploratory activity matching |
| [evidence/](evidence/) | Aggregate TEST metrics by partition or training seed, paired ablation deltas, and matching diagnostics |
| [sife20/features.py](sife20/features.py) | SIFE44 and Pure36 feature extraction |
| [figures/camera_ready/](figures/camera_ready/) | The five manuscript PDFs, editable draw.io layouts, and the statistical plot ledger |
| [code/](code/) | Table reproduction, figure redraw, and result verification |
| [CITATION.cff](CITATION.cff) | Citation metadata |

## Reproduce the tables and figures

Use Python 3.11 or later. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python code/reproduce_tables.py
python code/redraw_figures.py
python code/verify_release.py
python -m unittest discover -s tests -p test_features.py
```

The replay writes freshly aggregated tables and redrawn figures to the ignored generated directory. It uses saved metrics, with no GPU or external dataset required. The aggregate exports support reproducing statistics and plots. Full model training and recomputing scores at the account level require the original inputs and applicable model implementations.

## Evaluation

The main suites share 20 repeated stratified 60/20/20 train/validation/test partitions (seeds 2001–2020) and five training seeds (12–16). Each partition has address-disjoint subsets. The fixed Meta-IFD release masks constitute a separate reference. The paired tests use approximate corrected resampling. Holm adjustment is applied to specified families within Main, Direct, and Shuffle.

In Main, X14 + SIFE44 improves mean test Macro-F1 in all 14 dataset–classifier settings. Seven of 28 augmentation contrasts meet the combined Holm threshold. The Direct suite compares adapted UFE12 and SIFE44 or Pure36 at the same incident-record scope, with X14 in every arm. It also evaluates their combined augmentation. No positive Direct contrast meets the combined Holm threshold. The Shuffle suite compares aligned and shuffled SIFE44 with the refitted X14 control. The activity-matched Phish sets retain relatively few fraud accounts and fail covariate balance in all partitions, while the Ponzi sets meet the specified balance criteria.

## Data source and sharing scope

The [Meta-IFD repository](https://github.com/GISec-Team/Meta-IFD) provides the reference implementation and instructions for obtaining the original Phish and Ponzi benchmarks. The public evidence consists of aggregate metrics and matching diagnostics. The source graph, account-level predictions, fitted models, mixed training notebooks, and upstream implementation are obtained separately from their respective sources where available.

The original feature extractor and its tests are distributed under the [MIT license](LICENSES/MIT.txt). See [the release scope](SCOPE.md) for the files covered by that grant and the scope of replication.
