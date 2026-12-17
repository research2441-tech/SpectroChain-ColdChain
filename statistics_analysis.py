"""Summary statistics and significance tests across repeated runs.

For each metric: mean, standard deviation and 95 % confidence interval per
configuration; an omnibus test (one-way ANOVA when every group passes the
Shapiro-Wilk test and Levene's test, otherwise Kruskal-Wallis); pairwise
comparisons of D against A, B and C with Holm correction (Welch t-test or
Mann-Whitney U, matching the omnibus choice); and effect sizes (eta squared
or epsilon squared, Cohen's d or rank-biserial r).
"""

import numpy as np
import pandas as pd
from scipy import stats


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return (x.mean() - h, x.mean() + h)


def summarise(runs: pd.DataFrame, metrics):
    rows = []
    for cfg, g in runs.groupby("config"):
        for m in metrics:
            x = g[m].astype(float)
            lo, hi = ci95(x)
            rows.append({"config": cfg, "metric": m, "mean": x.mean(), "sd": x.std(ddof=1),
                         "ci95_low": lo, "ci95_high": hi, "n": int(x.notna().sum())})
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (p.size - rank) * p[i]))
        adj[i] = running
    return adj


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


def test_metric(runs: pd.DataFrame, metric: str, reference: str = "D"):
    groups = {c: g[metric].dropna().astype(float).to_numpy() for c, g in runs.groupby("config")}
    names = sorted(groups)
    data = [groups[c] for c in names]
    if any(x.size < 3 for x in data):
        return {"metric": metric, "test": "not tested (fewer than 3 values)", "statistic": np.nan,
                "p": np.nan, "effect": None, "effect_size": np.nan}, pd.DataFrame()
    if np.ptp(np.concatenate(data)) == 0:
        return {"metric": metric, "test": "not tested (all values identical)", "statistic": np.nan,
                "p": np.nan, "effect": None, "effect_size": np.nan}, pd.DataFrame()
    if any(np.ptp(x) == 0 for x in data):
        parametric = False
    else:
        normal = all(stats.shapiro(x).pvalue > 0.05 for x in data if x.size >= 3)
        parametric = normal and stats.levene(*data).pvalue > 0.05
    n_tot, k = sum(x.size for x in data), len(data)
    if parametric:
        f, p = stats.f_oneway(*data)
        grand = np.concatenate(data).mean()
        ss_b = sum(x.size * (x.mean() - grand) ** 2 for x in data)
        ss_t = ((np.concatenate(data) - grand) ** 2).sum()
        omnibus = {"test": "ANOVA", "statistic": f, "p": p, "effect": "eta2",
                   "effect_size": ss_b / ss_t if ss_t else 0.0}
    else:
        h, p = stats.kruskal(*data)
        omnibus = {"test": "Kruskal-Wallis", "statistic": h, "p": p, "effect": "epsilon2",
                   "effect_size": (h - k + 1) / (n_tot - k)}
    pair_rows = []
    for c in names:
        if c == reference:
            continue
        a, b = groups[reference], groups[c]
        if parametric:
            res = stats.ttest_ind(a, b, equal_var=False)
            es, es_name = cohens_d(a, b), "cohen_d"
        else:
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            es, es_name = 1 - 2 * res.statistic / (a.size * b.size), "rank_biserial"
        pair_rows.append({"metric": metric, "comparison": f"{reference} vs {c}", "p_raw": res.pvalue,
                          "effect": es_name, "effect_size": es})
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        pairs["p_holm"] = holm(pairs["p_raw"])
    omnibus["metric"] = metric
    return omnibus, pairs
