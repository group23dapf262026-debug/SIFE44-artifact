"""Reproduce the seven-classifier tables from frozen aggregate TEST evidence."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "evidence"
OUT_DIR = ROOT / "generated" / "tables"

MODEL_ORDER = ['rf', 'lightgbm', 'xgboost', 'sage', 'gat', 'rgcn', 'metaifd']
MODEL_GROUP = {
    'rf': 'original_5',
    'lightgbm': 'original_5',
    'sage': 'original_5',
    'gat': 'original_5',
    'metaifd': 'original_5',
    'xgboost': 'postreview_2',
    'rgcn': 'postreview_2',
}
MODEL_FAMILY = {
    'rf': 'Tabular',
    'lightgbm': 'Tabular',
    'xgboost': 'Tabular',
    'sage': 'Homogeneous GNN',
    'gat': 'Homogeneous GNN',
    'rgcn': 'Heterogeneous GNN',
    'metaifd': 'Heterogeneous GNN',
}
CORRECTION_RATIO = {'Phish': 553 / 1656, 'Ponzi': 269 / 804}


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind='mergesort')
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def corrected_resampling(deltas_pp: np.ndarray, dataset: str) -> dict:
    v = np.asarray(deltas_pp, dtype=np.float64)
    assert len(v) == 20 and np.isfinite(v).all()
    ratio = CORRECTION_RATIO[dataset]
    mean = float(v.mean())
    sd = float(v.std(ddof=1))
    se = float(np.sqrt((1.0 / 20.0 + ratio) * sd**2))
    p = float(2.0 * stats.t.sf(abs(mean / se), 19)) if se > 0 else (1.0 if mean == 0.0 else 0.0)
    hw = float(stats.t.ppf(0.975, 19) * se)
    return dict(
        mean_delta_pp=mean,
        sd_delta_pp=sd,
        corrected_se_pp=se,
        ci95_low_pp=mean - hw,
        ci95_high_pp=mean + hw,
        two_sided_p=p,
        wins=int((v > 0).sum()),
        ties=int((v == 0).sum()),
        losses=int((v < 0).sum()),
        min_delta_pp=float(v.min()),
        max_delta_pp=float(v.max()),
        median_delta_pp=float(np.median(v)),
        p10_delta_pp=float(np.percentile(v, 10)),
        p90_delta_pp=float(np.percentile(v, 90)),
    )


def sort_by_model(df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    out = df.copy()
    out['_m_ord'] = out['model'].map(order_map)
    cols = ['dataset', '_m_ord'] + (extra_cols or [])
    out = out.sort_values(cols).drop(columns=['_m_ord']).reset_index(drop=True)
    return out


def read_evidence(name):
    return pd.read_csv(INPUTS / name, float_precision="round_trip")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference = read_evidence("released_mask_seed_metrics.csv")
    metrics = ["macro_f1", "micro_f1", "binary_f1", "precision", "recall", "accuracy", "average_precision", "roc_auc", "fpr"]
    ref_rows = []
    for (ds, model, arm), group in reference.groupby(["dataset", "model", "arm"]):
        assert len(group) == 5
        available_metrics = metrics + ["pr_auc", "recall_at_fpr_le_1pct"]
        for metric in available_metrics:
            values = group[metric].dropna().to_numpy(dtype=float) * 100.0
            if values.size == 0:
                continue
            assert values.size == 5
            ref_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model],
                cohort_group=MODEL_GROUP[model], arm=arm, metric=metric,
                mean_percent=float(values.mean()), sd_pp=float(values.std(ddof=1)),
            ))
    sort_by_model(pd.DataFrame(ref_rows), ["metric"]).to_csv(
        OUT_DIR / "01_released_mask_reference_7model.csv", index=False
    )

    main_sm = read_evidence("main_split_means.csv")
    assert len(main_sm) == 1080
    main_summary_rows = []
    metrics_9 = ['macro_f1', 'micro_f1', 'binary_f1', 'precision', 'recall', 'accuracy', 'average_precision', 'roc_auc', 'fpr']
    for (ds, model, arm), g in main_sm.groupby(['dataset', 'model', 'arm']):
        assert len(g) == 20
        for m in metrics_9:
            vals = g[m].to_numpy(np.float64) * 100.0
            main_summary_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                arm=arm, metric=m, mean_percent=float(vals.mean()), sd_across_split_means_pp=float(vals.std(ddof=1)),
            ))
    main_summary = sort_by_model(pd.DataFrame(main_summary_rows), ['arm', 'metric'])
    main_summary.to_csv(OUT_DIR / '02_main_summary_7model.csv', index=False)

    # Paired contrasts + Holm families (orig20, postreview8, all28)
    main_paired_rows = []
    for (ds, model), g in main_sm.groupby(['dataset', 'model']):
        piv = g.pivot(index='split_seed', columns='arm', values='macro_f1').sort_index()
        x14_sd_pp = float(piv['X14'].std(ddof=1) * 100.0)
        for contrast, cand, ctrl in [
            ('Pure36_minus_X14', 'X14_Pure36', 'X14'),
            ('SIFE44_minus_X14', 'X14_SIFE44', 'X14'),
            ('SIFE44_minus_Pure36_main', 'X14_SIFE44', 'X14_Pure36'),
            ('Pure36_only_minus_X14', 'Pure36', 'X14'),
        ]:
            if cand not in piv.columns:
                continue
            d_pp = (piv[cand] - piv[ctrl]).to_numpy(np.float64) * 100.0
            res = corrected_resampling(d_pp, ds)
            main_paired_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                contrast=contrast, candidate=cand, control=ctrl,
                baseline_x14_sd_pp=x14_sd_pp,
                gain_to_baseline_sd_ratio=res['mean_delta_pp'] / x14_sd_pp,
                **res,
            ))
    main_paired = sort_by_model(pd.DataFrame(main_paired_rows), ['contrast'])

    # Apply Holm-Bonferroni on the primary two-arm family (Pure36_minus_X14, SIFE44_minus_X14)
    is_primary = main_paired['contrast'].isin(['Pure36_minus_X14', 'SIFE44_minus_X14'])
    for col in ('holm_p_orig20', 'holm_p_postreview8', 'holm_p_all28'):
        main_paired[col] = np.nan
    m_orig20 = is_primary & (main_paired['cohort_group'] == 'original_5')
    m_post8 = is_primary & (main_paired['cohort_group'] == 'postreview_2')
    assert int(m_orig20.sum()) == 20 and int(m_post8.sum()) == 8 and int(is_primary.sum()) == 28
    main_paired.loc[m_orig20, 'holm_p_orig20'] = holm_bonferroni(main_paired.loc[m_orig20, 'two_sided_p'].to_numpy())
    main_paired.loc[m_post8, 'holm_p_postreview8'] = holm_bonferroni(main_paired.loc[m_post8, 'two_sided_p'].to_numpy())
    main_paired.loc[is_primary, 'holm_p_all28'] = holm_bonferroni(main_paired.loc[is_primary, 'two_sided_p'].to_numpy())

    main_paired.to_csv(OUT_DIR / "03_main_paired_holm_7model.csv", index=False)

    abl_part = read_evidence("ablation_split_deltas.csv")
    group_label = {
        'X14_Pure36': 'intensity8',
        'without_distribution20': 'distribution20',
        'without_flow8': 'flow8',
        'without_counterparty8': 'counterparty8',
    }
    abl_rows = []
    for (ds, model, rem), g in abl_part.groupby(['dataset', 'model', 'removed_arm']):
        g = g.sort_values('split_seed')
        res = corrected_resampling(g['contribution_full_minus_removed_pp'].to_numpy(np.float64), ds)
        abl_rows.append(dict(
            dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
            removed_arm=rem, removed_group=group_label[rem], **res,
        ))
    abl_df = sort_by_model(pd.DataFrame(abl_rows), ['removed_group'])
    abl_df.to_csv(OUT_DIR / '06_ablation_group_contributions_7model.csv', index=False)

    # Paired uncertainty table matching evidence/paired_uncertainty.csv schema across all 7 models
    pu_rows = []
    for row in main_paired[main_paired['contrast'].isin(['Pure36_minus_X14', 'SIFE44_minus_X14', 'SIFE44_minus_Pure36_main'])].itertuples(index=False):
        pu_rows.append(dict(
            dataset=row.dataset, model=row.model, family=row.family, cohort_group=row.cohort_group,
            contrast=row.contrast, baseline_x14_sd_pp=row.baseline_x14_sd_pp,
            mean_pp=row.mean_delta_pp, sd_pp=row.sd_delta_pp, corrected_se_pp=row.corrected_se_pp,
            corrected_ci_lower=row.ci95_low_pp, corrected_ci_upper=row.ci95_high_pp,
            two_sided_p=row.two_sided_p, wins=row.wins, n=20,
            gain_to_baseline_sd_ratio=row.gain_to_baseline_sd_ratio,
        ))
    x14_sd_map = main_paired.drop_duplicates(['dataset', 'model']).set_index(['dataset', 'model'])['baseline_x14_sd_pp'].to_dict()
    for row in abl_df[abl_df['removed_arm'] == 'X14_Pure36'].itertuples(index=False):
        bsd = x14_sd_map[(row.dataset, row.model)]
        pu_rows.append(dict(
            dataset=row.dataset, model=row.model, family=row.family, cohort_group=row.cohort_group,
            contrast='intensity_ablation', baseline_x14_sd_pp=bsd,
            mean_pp=row.mean_delta_pp, sd_pp=row.sd_delta_pp, corrected_se_pp=row.corrected_se_pp,
            corrected_ci_lower=row.ci95_low_pp, corrected_ci_upper=row.ci95_high_pp,
            two_sided_p=row.two_sided_p, wins=row.wins, n=20,
            gain_to_baseline_sd_ratio=row.mean_delta_pp / bsd,
        ))
    pu_df = sort_by_model(pd.DataFrame(pu_rows), ['contrast'])
    pu_df.to_csv(OUT_DIR / "04_paired_uncertainty_pure36_intensity_7model.csv", index=False)

    rank_cols = ["average_precision", "trapezoid_pr_auc", "recall_at_test_fpr_le_1pct", "attained_test_fpr", "macro_f1"]
    rank_fits = read_evidence("ranking_seed_metrics.csv")
    assert len(rank_fits) == 5400
    keys = ["dataset", "model", "arm", "split_seed"]
    assert rank_fits.groupby(keys).model_seed.nunique().eq(5).all()
    all_rank_sm = rank_fits.groupby(keys)[rank_cols].mean().reset_index()
    all_ponzi_sm = all_rank_sm[all_rank_sm.dataset == "Ponzi"]
    ponzi_fits = rank_fits[rank_fits.dataset == "Ponzi"].merge(
        read_evidence("matching_balance_coverage.csv")[["dataset", "split_seed", "test_positive"]],
        on=["dataset", "split_seed"], validate="many_to_one",
    )
    # Low-FPR recall is an integer true-positive count over the positive
    # TEST support. Use exact counts to resolve ties across platforms.
    true_positive_estimate = ponzi_fits["recall_at_test_fpr_le_1pct"] * ponzi_fits["test_positive"]
    true_positive_count = np.rint(true_positive_estimate).astype(np.int64)
    np.testing.assert_allclose(true_positive_estimate, true_positive_count, rtol=0, atol=1e-10)
    ponzi_hits = ponzi_fits.assign(true_positives=true_positive_count).groupby(
        ["model", "split_seed", "arm"]
    ).true_positives.sum()

    all_rank_rows = []
    for (ds, model, arm), g in all_rank_sm.groupby(['dataset', 'model', 'arm']):
        assert len(g) == 20
        rd = dict(dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model], arm=arm)
        for c in rank_cols:
            vals = g[c].to_numpy(np.float64) * 100.0
            rd[f'{c}_mean_pct'] = float(vals.mean())
            rd[f'{c}_sd_pp'] = float(vals.std(ddof=1))
        all_rank_rows.append(rd)
    all_rank_df = sort_by_model(pd.DataFrame(all_rank_rows), ['arm'])
    all_rank_df.to_csv(OUT_DIR / '05b_main_all_ranking_and_low_fpr_7model.csv', index=False)

    all_rank_df[all_rank_df.dataset == "Ponzi"].to_csv(
        OUT_DIR / "05_ponzi_low_fpr_and_prauc_7model.csv", index=False
    )

    ponzi_rank_paired = []
    for model, g in all_ponzi_sm.groupby('model'):
        for metric in ('trapezoid_pr_auc', 'average_precision', 'recall_at_test_fpr_le_1pct'):
            piv = g.pivot(index='split_seed', columns='arm', values=metric).sort_index()
            for cand in ('X14_Pure36', 'X14_SIFE44'):
                d_pp = (piv[cand] - piv['X14']).to_numpy(np.float64) * 100.0
                res = corrected_resampling(d_pp, 'Ponzi')
                if metric == 'recall_at_test_fpr_le_1pct':
                    hit_pivot = ponzi_hits.loc[model].unstack('arm')
                    hit_delta = hit_pivot[cand] - hit_pivot['X14']
                    res.update(
                        wins=int((hit_delta > 0).sum()),
                        ties=int((hit_delta == 0).sum()),
                        losses=int((hit_delta < 0).sum()),
                    )
                ponzi_rank_paired.append(dict(
                    dataset='Ponzi', model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                    metric=metric, candidate=cand, control='X14', **res,
                ))
    sort_by_model(pd.DataFrame(ponzi_rank_paired), ['metric', 'candidate']).to_csv(
        OUT_DIR / '05c_ponzi_ranking_paired_deltas_7model.csv', index=False
    )

    match_cols = ["macro_f1", "binary_f1", "precision", "recall", "fpr", "average_precision", "roc_auc"]
    all_match_sm = read_evidence("matched_split_means.csv")
    assert len(all_match_sm) == 1080
    match_sum_rows = []
    for (ds, model, arm), g in all_match_sm.groupby(['dataset', 'model', 'arm']):
        assert len(g) == 20
        for m in match_cols:
            vals = g[m].to_numpy(np.float64) * 100.0
            match_sum_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                arm=arm, metric=m, mean_percent=float(vals.mean()), sd_across_split_means_pp=float(vals.std(ddof=1)),
            ))
    match_sum_df = sort_by_model(pd.DataFrame(match_sum_rows), ['arm', 'metric'])
    match_sum_df.to_csv(OUT_DIR / '09_activity_matching_7model_summary.csv', index=False)

    match_paired_rows = []
    for (ds, model), g in all_match_sm.groupby(['dataset', 'model']):
        piv = g.pivot(index='split_seed', columns='arm', values='macro_f1').sort_index()
        for cand in ('Pure36', 'X14_Pure36', 'X14_SIFE44'):
            if cand not in piv.columns:
                continue
            d_pp = (piv[cand] - piv['X14']).to_numpy(np.float64) * 100.0
            res = corrected_resampling(d_pp, ds)
            match_paired_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                candidate=cand, control='X14', **res,
            ))
    match_paired_df = sort_by_model(pd.DataFrame(match_paired_rows), ['candidate'])
    match_paired_df.to_csv(OUT_DIR / '09b_activity_matching_7model_paired.csv', index=False)

    dir_sm = read_evidence("direct_split_means.csv")
    assert len(dir_sm) == 1400
    dir_sum_rows = []
    for (ds, model, arm), g in dir_sm.groupby(['dataset', 'model', 'arm']):
        assert len(g) == 20
        for m in ('macro_f1', 'average_precision', 'roc_auc', 'fpr', 'recall', 'precision'):
            vals = g[m].to_numpy(np.float64) * 100.0
            dir_sum_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                arm=arm, metric=m, mean_percent=float(vals.mean()), sd_across_split_means_pp=float(vals.std(ddof=1)),
            ))
    sort_by_model(pd.DataFrame(dir_sum_rows), ['arm', 'metric']).to_csv(
        OUT_DIR / '07_direct_ufe12_vs_sife44_summary_7model.csv', index=False
    )

    dir_pairs = [
        ('X14_SIFE44', 'X14_UFE12'),
        ('X14_Pure36', 'X14_UFE12'),
        ('X14_UFE12_SIFE44', 'X14_UFE12'),
        ('X14_UFE12_Pure36', 'X14_UFE12'),
    ]
    dir_paired_rows = []
    for (ds, model), g in dir_sm.groupby(['dataset', 'model']):
        piv = g.pivot(index='split_seed', columns='arm', values='macro_f1').sort_index()
        for cand, ctrl in dir_pairs:
            d_pp = (piv[cand] - piv[ctrl]).to_numpy(np.float64) * 100.0
            res = corrected_resampling(d_pp, ds)
            dir_paired_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                candidate=cand, control=ctrl, **res,
            ))
    dir_paired = sort_by_model(pd.DataFrame(dir_paired_rows), ['candidate'])
    d_orig40 = dir_paired['cohort_group'] == 'original_5'
    d_post16 = dir_paired['cohort_group'] == 'postreview_2'
    assert int(d_orig40.sum()) == 40 and int(d_post16.sum()) == 16 and len(dir_paired) == 56
    dir_paired['holm_p_orig40'] = np.nan
    dir_paired['holm_p_postreview16'] = np.nan
    dir_paired.loc[d_orig40, 'holm_p_orig40'] = holm_bonferroni(dir_paired.loc[d_orig40, 'two_sided_p'].to_numpy())
    dir_paired.loc[d_post16, 'holm_p_postreview16'] = holm_bonferroni(dir_paired.loc[d_post16, 'two_sided_p'].to_numpy())
    dir_paired['holm_p_all56'] = holm_bonferroni(dir_paired['two_sided_p'].to_numpy())

    # Cross-check against original 40-test direct/corrected_sensitivity.csv
    dir_paired.to_csv(OUT_DIR / "07b_direct_paired_holm_7model.csv", index=False)

    shuf_sm = read_evidence("shuffle_split_means.csv")
    assert len(shuf_sm) == 840
    shuf_sum_rows = []
    for (ds, model, arm), g in shuf_sm.groupby(['dataset', 'model', 'arm']):
        assert len(g) == 20
        for m in ('macro_f1', 'average_precision', 'roc_auc', 'fpr'):
            vals = g[m].to_numpy(np.float64) * 100.0
            shuf_sum_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                arm=arm, metric=m, mean_percent=float(vals.mean()), sd_across_split_means_pp=float(vals.std(ddof=1)),
            ))
    sort_by_model(pd.DataFrame(shuf_sum_rows), ['arm', 'metric']).to_csv(
        OUT_DIR / '08_shuffle_summary_7model.csv', index=False
    )

    shuf_pairs = [
        ('X14_SIFE44', 'X14'),
        ('X14_SHUFFLED_SIFE44', 'X14'),
        ('X14_SIFE44', 'X14_SHUFFLED_SIFE44'),
    ]
    shuf_paired_rows = []
    for (ds, model), g in shuf_sm.groupby(['dataset', 'model']):
        piv = g.pivot(index='split_seed', columns='arm', values='macro_f1').sort_index()
        for cand, ctrl in shuf_pairs:
            d_pp = (piv[cand] - piv[ctrl]).to_numpy(np.float64) * 100.0
            res = corrected_resampling(d_pp, ds)
            shuf_paired_rows.append(dict(
                dataset=ds, model=model, family=MODEL_FAMILY[model], cohort_group=MODEL_GROUP[model],
                candidate=cand, control=ctrl, **res,
            ))
    shuf_paired = sort_by_model(pd.DataFrame(shuf_paired_rows), ['candidate', 'control'])
    s_orig30 = shuf_paired['cohort_group'] == 'original_5'
    s_post12 = shuf_paired['cohort_group'] == 'postreview_2'
    assert int(s_orig30.sum()) == 30 and int(s_post12.sum()) == 12 and len(shuf_paired) == 42
    shuf_paired['holm_p_orig30'] = np.nan
    shuf_paired['holm_p_postreview12'] = np.nan
    shuf_paired.loc[s_orig30, 'holm_p_orig30'] = holm_bonferroni(shuf_paired.loc[s_orig30, 'two_sided_p'].to_numpy())
    shuf_paired.loc[s_post12, 'holm_p_postreview12'] = holm_bonferroni(shuf_paired.loc[s_post12, 'two_sided_p'].to_numpy())
    shuf_paired['holm_p_all42'] = holm_bonferroni(shuf_paired['two_sided_p'].to_numpy())

    shuf_paired.to_csv(OUT_DIR / "08b_shuffle_paired_holm_7model.csv", index=False)
    print(f"Reproduced 14 result tables in {OUT_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
