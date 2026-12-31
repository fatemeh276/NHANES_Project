"""Phase 3 statistical inference script for NHANES 2021-2023 data."""

import os
import warnings
from functools import reduce
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.weightstats import DescrStatsW
from statsmodels.stats.multicomp import pairwise_tukeyhsd

warnings.filterwarnings("ignore")

# Set plot style
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")


def load_and_prepare_data(data_dir):
    """Load, merge, filter, and clean NHANES 2021-2023 analytical dataset."""
    print("Loading and preparing NHANES 2021-2023 analytical dataset...")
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
        available_cols = [c for c in cols if c in df.columns]
        dfs.append(df[available_cols])

    df_merged = reduce(lambda left, right: pd.merge(left, right, on="SEQN", how="inner"), dfs)

    # Filter adults >= 20 years and valid survey weights
    df_adult = df_merged[(df_merged["RIDAGEYR"] >= 20) & (df_merged["WTMEC2YR"] > 0)].copy()

    # Calculate mean systolic and diastolic BP
    sy_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df_adult.columns]
    di_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in df_adult.columns]
    df_adult["BPX_SY_MEAN"] = df_adult[sy_cols].mean(axis=1)
    df_adult["BPX_DI_MEAN"] = df_adult[di_cols].mean(axis=1)

    # Clean missing/invalid values
    req_cols = ["BPX_SY_MEAN", "BPX_DI_MEAN", "BMXBMI", "RIAGENDR", "RIDAGEYR"]
    df_clean = df_adult.dropna(subset=req_cols).copy()
    df_clean = df_clean[df_clean["BPX_SY_MEAN"] > df_clean["BPX_DI_MEAN"]]

    # Clinical indicators
    df_clean["Hypertension"] = (df_clean["BPX_SY_MEAN"] >= 130).astype(int)
    df_clean["Obese"] = (df_clean["BMXBMI"] >= 30).astype(int)
    df_clean["Gender_Label"] = df_clean["RIAGENDR"].map({1: "Men", 2: "Women"})

    # BMI Categories for ANOVA
    bins = [0, 25.0, 30.0, 35.0, 150.0]
    labels = [
        "Normal/Under (<25)",
        "Overweight (25-29.9)",
        "Obese I (30-34.9)",
        "Obese II+ (>=35)",
    ]
    df_clean["BMI_Category"] = pd.cut(
        df_clean["BMXBMI"], bins=bins, labels=labels, right=False
    )

    return df_clean


def cohens_d(group1, group2):
    """Compute pooled-SD Cohen's d between two independent groups."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / pooled_sd


def main():
    """Run all Phase 3 estimation, simulation, hypothesis testing, and ANOVA tasks."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = load_and_prepare_data(data_dir)
    n_total = len(df)
    print("=" * 68)
    print("  Executing Phase 3: Sampling, Estimation & Statistical Inference")
    print("=" * 68)
    print(f"Total Valid Analytical Sample Size (N): {n_total}\n")

    # -------------------------------------------------------------------------
    # Task 1: Parameters & Estimators
    # -------------------------------------------------------------------------
    sbp = df["BPX_SY_MEAN"].values
    hyp = df["Hypertension"].values

    mean_sbp = np.mean(sbp)
    sd_sbp = np.std(sbp, ddof=1)
    se_sbp = sd_sbp / np.sqrt(n_total)

    p_hyp = np.mean(hyp)
    se_hyp = np.sqrt(p_hyp * (1 - p_hyp) / n_total)

    print("-" * 68)
    print("1. Population Parameters & Point Estimators")
    print("-" * 68)
    print(f"Parameter 1 (Mean Systolic BP): Estimator = {mean_sbp:.2f} mmHg (SE = {se_sbp:.4f})")
    print(
        f"Parameter 2 (Hypertension Proportion): Estimator = {p_hyp:.4f} "
        f"({p_hyp * 100:.2f}%, SE = {se_hyp:.4f})\n"
    )

    # -------------------------------------------------------------------------
    # Task 2: Sampling Distribution & Standard Error Simulation
    # -------------------------------------------------------------------------
    np.random.seed(42)
    sample_size = 100
    n_reps = 1000
    sample_means = [
        np.mean(np.random.choice(sbp, size=sample_size, replace=True)) for _ in range(n_reps)
    ]

    emp_se = np.std(sample_means, ddof=1)
    theo_se = sd_sbp / np.sqrt(sample_size)

    print("-" * 68)
    print(f"2. Sampling Distribution Simulation (n = {sample_size}, reps = {n_reps})")
    print("-" * 68)
    print(f"Mean of Sample Means: {np.mean(sample_means):.2f} mmHg")
    print(f"Empirical Standard Error (SD of sample means): {emp_se:.4f} mmHg")
    print(f"Theoretical Standard Error (s / sqrt(n)): {theo_se:.4f} mmHg\n")

    plt.figure(figsize=(8, 5))
    sns.histplot(sample_means, bins=30, kde=True, color="#2b5c8f", stat="density", alpha=0.6)
    x_grid = np.linspace(min(sample_means), max(sample_means), 200)
    plt.plot(
        x_grid,
        stats.norm.pdf(x_grid, mean_sbp, theo_se),
        "r--",
        lw=2,
        label=f"Theoretical Normal (SE={theo_se:.2f})",
    )
    plt.axvline(
        mean_sbp, color="black", linestyle=":", lw=1.5, label=f"Population Mean ({mean_sbp:.2f})"
    )
    plt.title(f"Sampling Distribution of Sample Mean SBP (n={sample_size}, 1000 Simulations)")
    plt.xlabel("Sample Mean Systolic Blood Pressure (mmHg)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "08_Sampling_Distribution.png"), dpi=300)
    plt.close()
    print("Figure saved: figures/08_Sampling_Distribution.png\n")

    # -------------------------------------------------------------------------
    # Task 3: Confidence Intervals for Single Parameters (95% CI)
    # -------------------------------------------------------------------------
    ci_sbp = stats.t.interval(0.95, df=n_total - 1, loc=mean_sbp, scale=se_sbp)
    z_crit = stats.norm.ppf(0.975)
    ci_hyp = (p_hyp - z_crit * se_hyp, p_hyp + z_crit * se_hyp)

    print("-" * 68)
    print("3. 95% Confidence Intervals for Single Parameters")
    print("-" * 68)
    print(f"Mean Systolic BP 95% CI: [{ci_sbp[0]:.2f}, {ci_sbp[1]:.2f}] mmHg")
    print(f"Hypertension Proportion 95% CI: [{ci_hyp[0] * 100:.2f}%, {ci_hyp[1] * 100:.2f}%]\n")

    # -------------------------------------------------------------------------
    # Path A-1: Weighted Population Estimation (WTMEC2YR)
    # -------------------------------------------------------------------------
    weights = df["WTMEC2YR"].values
    d_sbp_w = DescrStatsW(sbp, weights=weights, ddof=1)
    w_mean_sbp = d_sbp_w.mean
    w_se_sbp = d_sbp_w.std_mean
    w_ci_sbp = d_sbp_w.tconfint_mean(alpha=0.05)

    d_hyp_w = DescrStatsW(hyp, weights=weights, ddof=1)
    w_prop_hyp = d_hyp_w.mean
    w_se_hyp = d_hyp_w.std_mean
    w_ci_hyp = d_hyp_w.tconfint_mean(alpha=0.05)

    print("-" * 68)
    print("Path A Requirement 1: Survey-Weighted Population Estimates (WTMEC2YR)")
    print("-" * 68)
    print(
        f"Weighted Mean SBP: {w_mean_sbp:.2f} mmHg | SE: {w_se_sbp:.4f} | "
        f"95% CI: [{w_ci_sbp[0]:.2f}, {w_ci_sbp[1]:.2f}]"
    )
    print(
        f"Weighted Hypertension Prop: {w_prop_hyp * 100:.2f}% | SE: {w_se_hyp * 100:.2f}% | "
        f"95% CI: [{w_ci_hyp[0] * 100:.2f}%, {w_ci_hyp[1] * 100:.2f}%]\n"
    )

    # -------------------------------------------------------------------------
    # Tasks 4, 5, 6, 9 & Path A-2: Two-Group Comparison, Hypothesis Tests & Effect Size
    # -------------------------------------------------------------------------
    print("-" * 68)
    print("4, 5, 6, 9 & Path A-2: Hypothesis Testing & Two-Group Comparisons")
    print("-" * 68)

    # Hypothesis Test 1: Mean SBP in Obese vs Non-Obese (Welch's t-test)
    sbp_obese = df[df["Obese"] == 1]["BPX_SY_MEAN"].values
    sbp_nonobese = df[df["Obese"] == 0]["BPX_SY_MEAN"].values

    diff_obese = np.mean(sbp_obese) - np.mean(sbp_nonobese)
    t_stat_1, p_val_1 = stats.ttest_ind(sbp_obese, sbp_nonobese, equal_var=False)

    # Welch-Satterthwaite CI for difference in means
    var_o = np.var(sbp_obese, ddof=1)
    var_n = np.var(sbp_nonobese, ddof=1)
    n_o, n_n = len(sbp_obese), len(sbp_nonobese)
    se_diff_1 = np.sqrt(var_o / n_o + var_n / n_n)
    df_welch_1 = (se_diff_1 ** 4) / (
        (var_o / n_o) ** 2 / (n_o - 1) + (var_n / n_n) ** 2 / (n_n - 1)
    )
    t_crit_1 = stats.t.ppf(0.975, df=df_welch_1)
    ci_diff_1 = (diff_obese - t_crit_1 * se_diff_1, diff_obese + t_crit_1 * se_diff_1)
    d_effect_1 = cohens_d(sbp_obese, sbp_nonobese)

    print("[Test 1] Welch's Two-Sample t-test: Mean SBP (Obese vs Non-Obese)")
    print(
        f"  Mean Obese (n={n_o}): {np.mean(sbp_obese):.2f} mmHg | "
        f"Mean Non-Obese (n={n_n}): {np.mean(sbp_nonobese):.2f} mmHg"
    )
    print(
        f"  Difference (Obese - Non-Obese): +{diff_obese:.2f} mmHg | "
        f"95% CI: [{ci_diff_1[0]:.2f}, {ci_diff_1[1]:.2f}]"
    )
    print(f"  t-statistic: {t_stat_1:.4f} | p-value: {p_val_1:.4e}")
    print(f"  Practical Effect Size (Cohen's d): {d_effect_1:.4f}\n")

    # Hypothesis Test 2: Hypertension Proportion in Men vs Women (Two-Proportion Z-test)
    men = df[df["Gender_Label"] == "Men"]["Hypertension"].values
    women = df[df["Gender_Label"] == "Women"]["Hypertension"].values
    p1, p2 = np.mean(men), np.mean(women)
    n1, n2 = len(men), len(women)
    p_pool = (np.sum(men) + np.sum(women)) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z_stat_2 = (p1 - p2) / se_pool
    p_val_2 = 2 * (1 - stats.norm.cdf(abs(z_stat_2)))

    se_unpooled = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    ci_diff_2 = ((p1 - p2) - z_crit * se_unpooled, (p1 - p2) + z_crit * se_unpooled)

    print("[Test 2] Two-Proportion Z-test: Hypertension Prevalence (Men vs Women)")
    print(f"  Men Prop (n={n1}): {p1 * 100:.2f}% | Women Prop (n={n2}): {p2 * 100:.2f}%")
    print(
        f"  Difference (Men - Women): +{(p1 - p2) * 100:.2f}% | "
        f"95% CI: [{ci_diff_2[0] * 100:.2f}%, {ci_diff_2[1] * 100:.2f}%]"
    )
    print(f"  Z-statistic: {z_stat_2:.4f} | p-value: {p_val_2:.4e}\n")

    # -------------------------------------------------------------------------
    # Task 7: Bootstrap Confidence Interval vs Standard Parametric CI
    # -------------------------------------------------------------------------
    print("-" * 68)
    print("7. Non-Parametric Bootstrap CI vs Standard CI (Skewed SBP Distribution)")
    print("-" * 68)
    n_boot = 5000
    boot_means = np.empty(n_boot)
    boot_medians = np.empty(n_boot)
    for i in range(n_boot):
        resample = np.random.choice(sbp, size=n_total, replace=True)
        boot_means[i] = np.mean(resample)
        boot_medians[i] = np.median(resample)

    ci_boot_mean = np.percentile(boot_means, [2.5, 97.5])
    ci_boot_median = np.percentile(boot_medians, [2.5, 97.5])

    print(
        f"Standard Parametric 95% CI for Mean SBP: [{ci_sbp[0]:.2f}, {ci_sbp[1]:.2f}] "
        f"(Width: {ci_sbp[1] - ci_sbp[0]:.3f})"
    )
    print(
        f"Bootstrap 95% Percentile CI for Mean SBP: [{ci_boot_mean[0]:.2f}, {ci_boot_mean[1]:.2f}] "
        f"(Width: {ci_boot_mean[1] - ci_boot_mean[0]:.3f})"
    )
    print(
        f"Bootstrap 95% Percentile CI for Median SBP ({np.median(sbp):.1f} mmHg): "
        f"[{ci_boot_median[0]:.2f}, {ci_boot_median[1]:.2f}]\n"
    )

    plt.figure(figsize=(8, 5))
    sns.histplot(boot_means, bins=40, kde=True, color="#2e8b57", alpha=0.6)
    plt.axvline(
        ci_boot_mean[0],
        color="red",
        linestyle="--",
        lw=2,
        label=f"Bootstrap 95% CI: [{ci_boot_mean[0]:.2f}, {ci_boot_mean[1]:.2f}]",
    )
    plt.axvline(ci_boot_mean[1], color="red", linestyle="--", lw=2)
    plt.axvline(
        ci_sbp[0],
        color="blue",
        linestyle=":",
        lw=2,
        label=f"Parametric 95% CI: [{ci_sbp[0]:.2f}, {ci_sbp[1]:.2f}]",
    )
    plt.axvline(ci_sbp[1], color="blue", linestyle=":", lw=2)
    plt.title("Bootstrap Distribution of Mean Systolic BP (5,000 Resamples)")
    plt.xlabel("Bootstrap Sample Mean SBP (mmHg)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "09_Bootstrap_CI.png"), dpi=300)
    plt.close()
    print("Figure saved: figures/09_Bootstrap_CI.png\n")

    # -------------------------------------------------------------------------
    # Tasks 8, 9 & Path A-3: One-Way ANOVA & Tukey HSD Post-Hoc Analysis
    # -------------------------------------------------------------------------
    print("-" * 68)
    print("8, 9 & Path A-3: One-Way ANOVA across BMI Categories & Post-Hoc")
    print("-" * 68)

    grouped = list(df.groupby("BMI_Category", observed=False))
    cat_names = [cat for cat, _ in grouped]
    groups = [group["BPX_SY_MEAN"].values for _, group in grouped]

    for cat, grp in zip(cat_names, groups):
        print(
            f"  {cat}: n={len(grp)}, Mean={np.mean(grp):.2f} mmHg, "
            f"SD={np.std(grp, ddof=1):.2f}"
        )

    # Levene's test for homogeneity of variances
    lev_stat, lev_p = stats.levene(*groups)
    # One-way ANOVA
    f_stat, p_val_anova = stats.f_oneway(*groups)
    # Kruskal-Wallis non-parametric check
    kw_stat, p_val_kw = stats.kruskal(*groups)

    # Effect size: Eta-squared (SS_between / SS_total)
    grand_mean = np.mean(sbp)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = sum((x - grand_mean) ** 2 for x in sbp)
    eta_sq = ss_between / ss_total

    print(f"\nLevene's Test for Equal Variances: F = {lev_stat:.4f}, p = {lev_p:.4e}")
    print(f"One-Way ANOVA Result: F-statistic = {f_stat:.4f}, p-value = {p_val_anova:.4e}")
    print(f"Kruskal-Wallis Non-Parametric Check: H = {kw_stat:.4f}, p-value = {p_val_kw:.4e}")
    print(
        f"ANOVA Effect Size (Eta-squared): {eta_sq:.4f} "
        f"({eta_sq * 100:.2f}% variance explained)\n"
    )

    # Post-Hoc Tukey HSD
    tukey = pairwise_tukeyhsd(endog=df["BPX_SY_MEAN"], groups=df["BMI_Category"], alpha=0.05)
    print("Post-Hoc Tukey HSD Pairwise Comparisons (Pinpointing Exact Differences):")
    print(tukey)

    # Plot ANOVA Boxplot with group means
    plt.figure(figsize=(9, 5.5))
    sns.boxplot(
        data=df,
        x="BMI_Category",
        y="BPX_SY_MEAN",
        palette="Set2",
        showmeans=True,
        meanprops={
            "marker": "o",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": "7",
        },
    )
    plt.title(
        f"Systolic Blood Pressure Across BMI Categories "
        f"(ANOVA F={f_stat:.2f}, p={p_val_anova:.2e})"
    )
    plt.xlabel("BMI Category (kg/m²)")
    plt.ylabel("Mean Systolic Blood Pressure (mmHg)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "10_ANOVA_Subgroups.png"), dpi=300)
    plt.close()
    print("\nFigure saved: figures/10_ANOVA_Subgroups.png")
    print("=" * 68)
    print("Phase 3 statistical inference completed successfully.")
    print("=" * 68)


if __name__ == "__main__":
    main()
    