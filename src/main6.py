"""Final synthesis and sensitivity analysis script for NHANES 2021-2023."""

import os
import warnings
from functools import reduce
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.weightstats import DescrStatsW
from scipy import stats

warnings.filterwarnings("ignore")


def load_data(data_dir):
    """Load, merge, and clean NHANES 2021-2023 analytical dataset."""
    files = {
        "demo": ("DEMO_L.XPT", ["SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]),
        "bpx": (
            "BPXO_L.XPT",
            ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
        ),
        "bmx": ("BMX_L.XPT", ["SEQN", "BMXBMI"]),
        "smq": ("SMQ_L.XPT", ["SEQN", "SMQ020"]),
    }

    dfs = []
    for _, (filename, cols) in files.items():
        path = os.path.join(data_dir, filename)
        df = pd.read_sas(path, encoding="infer")
        available = [c for c in cols if c in df.columns]
        dfs.append(df[available])

    merged = reduce(lambda left, right: pd.merge(left, right, on="SEQN", how="inner"), dfs)
    sy_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in merged.columns]
    di_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in merged.columns]

    merged["SBP_MEAN"] = merged[sy_cols].mean(axis=1)
    merged["DBP_MEAN"] = merged[di_cols].mean(axis=1)
    merged["is_male"] = (merged["RIAGENDR"] == 1).astype(int)

    req = ["SBP_MEAN", "DBP_MEAN", "BMXBMI", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]
    clean = merged.dropna(subset=req).copy()
    clean = clean[
        (clean["RIDAGEYR"] >= 20)
        & (clean["WTMEC2YR"] > 0)
        & (clean["SBP_MEAN"] > clean["DBP_MEAN"])
        & (clean["BMXBMI"] > 0)
    ].copy()
    return clean


def main():
    """Run sensitivity, bootstrap, subgroup, outlier, and weighted comparisons."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    df = load_data(data_dir)
    n_total = len(df)
    print(f"Base analytical sample (N): {n_total}")

    # Task 2: Sample definition sensitivity (e.g., excluding extreme BMI >= 60)
    df_sample_alt = df[df["BMXBMI"] < 60].copy()
    model_base = smf.ols("SBP_MEAN ~ BMXBMI + RIDAGEYR + is_male", data=df).fit()
    model_alt_sample = smf.ols("SBP_MEAN ~ BMXBMI + RIDAGEYR + is_male", data=df_sample_alt).fit()
    print(
        f"[Task 2 - Sample Sens] Base BMI coef={model_base.params['BMXBMI']:.4f} (N={n_total}) | "
        f"BMI<60 coef={model_alt_sample.params['BMXBMI']:.4f} (N={len(df_sample_alt)})"
    )

    # Task 3: Variable definition sensitivity (Hypertension >=130 vs >=140)
    htn_130 = (df["SBP_MEAN"] >= 130).astype(int)
    htn_140 = (df["SBP_MEAN"] >= 140).astype(int)
    print(
        f"[Task 3 - Var Sens] HTN>=130: {htn_130.mean()*100:.2f}% | "
        f"HTN>=140: {htn_140.mean()*100:.2f}%"
    )

    # Task 4: Outlier / influential point sensitivity (Cook's D > 4/N)
    influence = model_base.get_influence()
    cooks_d = influence.cooks_distance[0]
    keep_mask = cooks_d <= (4.0 / n_total)
    model_no_infl = smf.ols("SBP_MEAN ~ BMXBMI + RIDAGEYR + is_male", data=df[keep_mask]).fit()
    print(
        f"[Task 4 - Outliers] Dropped={int((~keep_mask).sum())} | "
        f"BMI coef: {model_base.params['BMXBMI']:.4f} -> {model_no_infl.params['BMXBMI']:.4f} | "
        f"R^2: {model_base.rsquared:.4f} -> {model_no_infl.rsquared:.4f}"
    )

    # Task 5: Parametric CI vs Bootstrap CI for mean SBP
    sbp = df["SBP_MEAN"].values
    mean_sbp = np.mean(sbp)
    se_sbp = np.std(sbp, ddof=1) / np.sqrt(n_total)
    ci_param = stats.t.interval(0.95, df=n_total - 1, loc=mean_sbp, scale=se_sbp)

    rng = np.random.default_rng(42)
    boot_means = [np.mean(rng.choice(sbp, size=n_total, replace=True)) for _ in range(2000)]
    ci_boot = np.percentile(boot_means, [2.5, 97.5])
    print(
        f"[Task 5 - CI vs Boot] Parametric=[{ci_param[0]:.2f}, {ci_param[1]:.2f}] | "
        f"Bootstrap=[{ci_boot[0]:.2f}, {ci_boot[1]:.2f}]"
    )

    # Task 6 & A3: Subgroup & logical heterogeneity (Age < 50 vs >= 50)
    young = df[df["RIDAGEYR"] < 50]
    older = df[df["RIDAGEYR"] >= 50]
    m_young = smf.ols("SBP_MEAN ~ BMXBMI + is_male", data=young).fit()
    m_older = smf.ols("SBP_MEAN ~ BMXBMI + is_male", data=older).fit()
    print(
        f"[Task 6 & A3 - Age Heterogeneity] <50 (n={len(young)}) BMI coef="
        f"{m_young.params['BMXBMI']:.4f} | >=50 (n={len(older)}) BMI coef="
        f"{m_older.params['BMXBMI']:.4f}"
    )

    # A1: Weighted vs Unweighted mean SBP & Hypertension prevalence
    desc_w = DescrStatsW(sbp, weights=df["WTMEC2YR"].values, ddof=1)
    ci_w = desc_w.tconfint_mean(alpha=0.05)
    print(
        f"[A1 - Weighted vs Unweighted] Unweighted Mean={mean_sbp:.2f} | "
        f"Weighted Mean={desc_w.mean:.2f} (95% CI: [{ci_w[0]:.2f}, {ci_w[1]:.2f}])"
    )


if __name__ == "__main__":
    main()