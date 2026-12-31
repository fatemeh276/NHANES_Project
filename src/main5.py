"""Phase 4 regression, correlation, collinearity, and diagnostics for NHANES."""

import os
import warnings
from functools import reduce
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")


def load_and_prepare_data(data_dir):
    """Load, merge, filter, and clean NHANES 2021-2023 data for regression."""
    files = {
        "demo": ("DEMO_L.XPT", ["SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]),
        "bpx": (
            "BPXO_L.XPT",
            ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
        ),
        "bmx": ("BMX_L.XPT", ["SEQN", "BMXBMI"]),
        "tchol": ("TCHOL_L.XPT", ["SEQN", "LBXTC"]),
    }

    dfs = []
    for _, (filename, cols) in files.items():
        path = os.path.join(data_dir, filename)
        df = pd.read_sas(path, encoding="infer")
        available_cols = [c for c in cols if c in df.columns]
        dfs.append(df[available_cols])

    df_merged = reduce(lambda left, right: pd.merge(left, right, on="SEQN", how="inner"), dfs)
    df_adult = df_merged[(df_merged["RIDAGEYR"] >= 20) & (df_merged["WTMEC2YR"] > 0)].copy()

    sy_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df_adult.columns]
    di_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in df_adult.columns]
    df_adult["BPX_SY_MEAN"] = df_adult[sy_cols].mean(axis=1)
    df_adult["BPX_DI_MEAN"] = df_adult[di_cols].mean(axis=1)

    req_cols = ["BPX_SY_MEAN", "BPX_DI_MEAN", "BMXBMI", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]
    df_clean = df_adult.dropna(subset=req_cols).copy()
    df_clean = df_clean[df_clean["BPX_SY_MEAN"] > df_clean["BPX_DI_MEAN"]]
    df_clean = df_clean[(df_clean["BMXBMI"] > 0) & (df_clean["BPX_SY_MEAN"] > 0)]

    # Binary indicator (0/1): Male = 1, Female = 0
    df_clean["is_male"] = (df_clean["RIAGENDR"] == 1).astype(int)
    df_clean["log_sbp"] = np.log(df_clean["BPX_SY_MEAN"])

    if "LBXTC" in df_clean.columns:
        df_clean["LBXTC"] = np.where(df_clean["LBXTC"] <= 0, np.nan, df_clean["LBXTC"])

    return df_clean


def compute_vif(df_predictors):
    """Compute Variance Inflation Factor (VIF) for numeric predictors."""
    design = df_predictors.assign(const=1.0)
    rows = []
    for i, col in enumerate(df_predictors.columns):
        vif_val = variance_inflation_factor(design.values, i)
        rows.append({"feature": col, "VIF": vif_val})
    return pd.DataFrame(rows)


def main():
    """Run Phase 4 correlation, OLS, multiple regression, VIF, and diagnostics."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = load_and_prepare_data(data_dir)
    n_total = len(df)
    print(f"Analytical Sample Size (N): {n_total}")

    # Task 10: Correlation vs Simple OLS (Tasks 2, 3, A1, A2)
    r_pearson, p_pearson = stats.pearsonr(df["BMXBMI"], df["BPX_SY_MEAN"])
    print(f"\n[Task 10] Pearson r (BMI vs SBP): {r_pearson:.4f} (p={p_pearson:.4e})")

    simple_model = smf.ols("BPX_SY_MEAN ~ BMXBMI", data=df).fit()
    simple_rmse = np.sqrt(simple_model.mse_resid)
    slope_ci = simple_model.conf_int().loc["BMXBMI"]
    print("\n--- [Tasks 2 & 3] Simple OLS: SBP ~ BMI ---")
    print(simple_model.summary().tables[1])
    print(
        f"Slope CI (95%): [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}] | "
        f"t={simple_model.tvalues['BMXBMI']:.4f}, p={simple_model.pvalues['BMXBMI']:.4e}"
    )
    print(f"R^2: {simple_model.rsquared:.4f} | RMSE: {simple_rmse:.4f}")

    # Plot 11: Scatter + OLS line
    plt.figure(figsize=(8, 5.5))
    sample_df = df.sample(n=min(2500, n_total), random_state=42)
    sns.regplot(
        x="BMXBMI",
        y="BPX_SY_MEAN",
        data=sample_df,
        scatter_kws={"alpha": 0.25, "color": "#2b5c8f"},
        line_kws={"color": "#c0392b", "lw": 2},
    )
    plt.title(
        f"Simple OLS: Systolic BP vs BMI "
        f"(r={r_pearson:.3f}, R²={simple_model.rsquared:.4f})"
    )
    plt.xlabel("BMI (kg/m²)")
    plt.ylabel("Mean Systolic BP (mmHg)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "11_Simple_Regression_OLS.png"), dpi=300)
    plt.close()

    # Tasks 4, 5, 6 & A2: Multiple OLS (Adjusted for Age & Indicator Gender)
    multi_model = smf.ols("BPX_SY_MEAN ~ BMXBMI + RIDAGEYR + is_male", data=df).fit()
    multi_rmse = np.sqrt(multi_model.mse_resid)
    print("\n--- [Tasks 4, 5, 6 & A2] Multiple OLS: SBP ~ BMI + RIDAGEYR + is_male ---")
    print(multi_model.summary().tables[1])
    print(
        f"Simple vs Multi BMI coef: {simple_model.params['BMXBMI']:.4f} -> "
        f"{multi_model.params['BMXBMI']:.4f}"
    )
    print(
        f"R^2: {simple_model.rsquared:.4f} -> {multi_model.rsquared:.4f} | "
        f"Adj R^2: {multi_model.rsquared_adj:.4f} | "
        f"RMSE: {simple_rmse:.4f} -> {multi_rmse:.4f}"
    )

    # Task 11: Multicollinearity check (Correlation matrix + VIF)
    pred_cols = ["BMXBMI", "RIDAGEYR", "is_male"]
    print("\n--- [Task 11] Predictor Correlation Matrix ---")
    print(df[pred_cols].corr().round(4))
    print("\n--- [Task 11] VIF Diagnostics ---")
    print(compute_vif(df[pred_cols]).to_string(index=False))

    # Tasks 8 & A3: Log transformation comparison (before vs after)
    log_model = smf.ols("log_sbp ~ BMXBMI + RIDAGEYR + is_male", data=df).fit()
    log_rmse = np.sqrt(log_model.mse_resid)
    print("\n--- [Tasks 8 & A3] Log-SBP Model Comparison ---")
    print(
        f"Linear OLS  -> R^2: {multi_model.rsquared:.4f}, RMSE: {multi_rmse:.4f} | "
        f"Log-SBP OLS -> R^2: {log_model.rsquared:.4f}, RMSE: {log_rmse:.4f}"
    )

    # Task 9: Confidence Interval (mean) vs Prediction Interval (new observation)
    new_obs = pd.DataFrame({"BMXBMI": [30.0], "RIDAGEYR": [45.0], "is_male": [1]})
    pred_summary = multi_model.get_prediction(new_obs).summary_frame(alpha=0.05)
    print("\n--- [Task 9] CI vs PI (BMI=30, Age=45, Male=1) ---")
    print(
        pred_summary[
            ["mean", "mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"]
        ]
    )

    # A4: Survey-Weighted Regression (WLS approximation using WTMEC2YR)
    wls_model = smf.wls(
        "BPX_SY_MEAN ~ BMXBMI + RIDAGEYR + is_male",
        data=df,
        weights=df["WTMEC2YR"],
    ).fit()
    print("\n--- [A4] WLS Regression (WTMEC2YR approximation) ---")
    print(wls_model.summary().tables[1])
    print(f"WLS R^2: {wls_model.rsquared:.4f}")

    # Tasks 7 & A3: Residual Diagnostics (Residuals vs Fitted, Q-Q plot, Cook's D)
    fitted = multi_model.fittedvalues
    resid = multi_model.resid
    influence = multi_model.get_influence()
    cooks_d = influence.cooks_distance[0]

    _, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].scatter(fitted, resid, alpha=0.25, color="#16a085")
    axes[0].axhline(0, color="#c0392b", linestyle="--", lw=1.8)
    axes[0].set_title("Residuals vs Fitted")
    axes[0].set_xlabel("Fitted SBP (mmHg)")
    axes[0].set_ylabel("Residuals")

    stats.probplot(resid, dist="norm", plot=axes[1])
    axes[1].set_title("Normal Q-Q Plot (Residuals)")

    axes[2].scatter(fitted, cooks_d, alpha=0.35, color="#8e44ad")
    axes[2].axhline(4 / n_total, color="#e67e22", linestyle="--", lw=1.5, label="4/N Threshold")
    axes[2].set_title("Cook's Distance")
    axes[2].set_xlabel("Fitted SBP (mmHg)")
    axes[2].set_ylabel("Cook's D")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "12_Regression_Diagnostics.png"), dpi=300)
    plt.close()
    print("\nSaved figures: 11_Simple_Regression_OLS.png and 12_Regression_Diagnostics.png")


if __name__ == "__main__":
    main()
    