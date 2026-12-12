"""Matplotlib and Seaborn visualization effects saving PNG charts to disk."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from fraud_detection.domain.constants import (
    COL_CITY,
    COL_DEVICE_TYPE,
    COL_ESTABLISHMENT_TYPE,
    COL_INTERNAL_SCORE,
    COL_IS_NEW_DEVICE,
    COL_SHIFT,
    COL_TARGET_BOOL,
    TARGET_COLUMN,
)
from fraud_detection.effects.io import ensure_dir
from fraud_detection.transformations.eda import (
    compute_24h_class_distribution,
    compute_censorship_zone_comparison,
    compute_daily_metrics,
    compute_hourly_acf,
    compute_hourly_heatmap_matrix,
    compute_impossible_travel_stats,
    compute_micro_to_macro_stats,
    compute_rolling_velocity_features,
    compute_stl_decomposition,
    prepare_eda_frame,
)
from fraud_detection.transformations.evaluation import compute_pr_curve_summary

sns.set_theme(style="whitegrid", rc={"figure.figsize": (8, 5)})


def _annotate_proportion_bars(ax: plt.Axes, min_height: float = 0.01) -> None:
    for container in ax.containers:
        for patch in container.patches:
            height = patch.get_height()
            if height > min_height:
                x = patch.get_x() + patch.get_width() / 2
                y = patch.get_y() + height / 2
                ax.text(
                    x,
                    y,
                    f"{height * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )


def save_mean_pr_curve_plot(
    validation_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Render and save the mean Precision-Recall curve across temporal folds."""
    summary = compute_pr_curve_summary(validation_df)
    out = Path(output_path)
    ensure_dir(out.parent)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axhline(
        y=summary["no_skill_baseline"],
        color="r",
        linestyle="--",
        lw=2,
        alpha=0.8,
        label=f"No Skill Baseline (PR-AUC = {summary['no_skill_baseline']:.4f})",
    )
    ax.plot(
        summary["mean_recall"],
        summary["mean_precision"],
        color="b",
        lw=3,
        alpha=0.9,
        label=(
            f"Mean PR Curve (PR-AUC = {summary['mean_pr_auc']:.4f} "
            f"$\\pm$ {summary['std_pr_auc']:.3f})"
        ),
    )
    ax.fill_between(
        summary["mean_recall"],
        summary["precision_lower"],
        summary["precision_upper"],
        color="grey",
        alpha=0.2,
        label="$\\pm$ 1 std. dev.",
    )
    ax.set_xlim([-0.05, 1.05])
    ax.set_ylim([-0.05, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        "Time Series Split - Mean Precision-Recall Curve Across Folds",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_eda_plots(df_raw: pd.DataFrame, plots_dir: str | Path) -> list[Path]:
    """Generate and persist all diagnostic EDA plots from raw historical transactions."""
    out_dir = ensure_dir(plots_dir)
    prepared = prepare_eda_frame(df_raw)
    saved: list[Path] = []

    # 1. Establishment proportion
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.histplot(
        data=prepared,
        x=COL_ESTABLISHMENT_TYPE,
        hue=COL_TARGET_BOOL,
        multiple="fill",
        shrink=0.5,
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Proportion of Fraud by Type of Establishment")
    _annotate_proportion_bars(ax)
    p1 = out_dir / "proporcao_fraudes_por_estabelecimento.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. City proportion
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.histplot(
        data=prepared,
        x=COL_CITY,
        hue=COL_TARGET_BOOL,
        multiple="fill",
        shrink=0.5,
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Fraud Proportion by City")
    _annotate_proportion_bars(ax)
    p2 = out_dir / "proporcao_fraudes_por_cidade.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. City x Establishment facet
    ordered_cats = prepared.assign(
        **{
            COL_ESTABLISHMENT_TYPE: pd.Categorical(
                prepared[COL_ESTABLISHMENT_TYPE],
                categories=sorted(prepared[COL_ESTABLISHMENT_TYPE].dropna().unique()),
                ordered=True,
            ),
            COL_CITY: pd.Categorical(
                prepared[COL_CITY],
                categories=sorted(prepared[COL_CITY].dropna().unique()),
                ordered=True,
            ),
        }
    )
    g_city_est = sns.displot(
        data=ordered_cats,
        x=COL_ESTABLISHMENT_TYPE,
        hue=COL_TARGET_BOOL,
        col=COL_CITY,
        col_wrap=3,
        multiple="fill",
        shrink=0.8,
        height=4.5,
        aspect=1.2,
    )
    g_city_est.set_axis_labels("Type of Establishment", "Proportion")
    g_city_est.set_titles(col_template="City: {col_name}")
    g_city_est.set_xticklabels(rotation=30, ha="right")
    g_city_est.fig.suptitle(
        "Proportion of Fraud by Type of Establishment in Each City",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    p3 = out_dir / "proporcao_fraudes_cidade_estabelecimento.png"
    g_city_est.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(g_city_est.fig)
    saved.append(p3)

    # 4. Daily volume vs fraud rate
    daily_df = compute_daily_metrics(df_raw)
    g_daily = sns.relplot(
        data=daily_df.melt(
            id_vars="datahora_transacao", value_vars=["total_tx", "fraud_rate_pct"]
        ),
        x="datahora_transacao",
        y="value",
        row="variable",
        kind="line",
        facet_kws={"sharey": False},
        aspect=3.5,
    )
    g_daily.fig.suptitle("Daily Transaction Volume vs. Fraud Rate (%)", y=1.02)
    p4 = out_dir / "daily_transactions_vol_vs_fraud_rate.png"
    g_daily.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(g_daily.fig)
    saved.append(p4)

    # 5. STL Decomposition
    stl_df = compute_stl_decomposition(daily_df).melt(
        id_vars="date", var_name="Component", value_name="Value"
    )
    g_stl = sns.relplot(
        data=stl_df,
        x="date",
        y="Value",
        row="Component",
        kind="line",
        height=2.2,
        aspect=4.5,
        facet_kws={"sharey": False},
    )
    g_stl.fig.suptitle("STL Decomposition of Daily Fraud Rate", y=1.02)
    p5 = out_dir / "daily_transactions_stl.png"
    g_stl.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(g_stl.fig)
    saved.append(p5)

    # 6. Intraday heatmap
    pivot_hour = compute_hourly_heatmap_matrix(df_raw)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot_hour, cmap="YlOrRd", cbar_kws={"label": "Fraud Rate (%)"}, ax=ax
    )
    ax.set(
        title="Fraud Concentration (%) by Hour and Day of Week",
        xlabel="Hour of Day",
        ylabel="Day of Week",
    )
    p6 = out_dir / "daily_transactions_heatmap.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # 7 & 8. Rolling velocity plots
    rolling_df = compute_rolling_velocity_features(df_raw)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=rolling_df[rolling_df["tx_count_1h"] <= 10],
        x="tx_count_1h",
        y=TARGET_COLUMN,
        hue="tx_count_1h",
        palette="Set2",
        legend=False,
        errorbar=None,
        ax=ax,
    )
    ax.set(
        title="Fraud Rate by Transaction Frequency in a 1-Hour Window",
        xlabel="Number of Transactions in the Last 1 Hour",
        ylabel="Fraud Rate",
    )
    p7 = out_dir / "fraud_rate_by_frequency_1h.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    fraud_dist_24h = compute_24h_class_distribution(rolling_df)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=fraud_dist_24h,
        x="tx_count_24h",
        y="percentage",
        hue=COL_TARGET_BOOL,
        palette=["steelblue", "darkred"],
        ax=ax,
    )
    ax.set(
        title="Distribution of 24-Hour Transaction Counts by Fraud Class",
        xlabel="Number of Transactions in 24h (tx_count_24h)",
        ylabel="Percentage within Class (%)",
    )
    legend = ax.legend(title="Is Fraud")
    if len(legend.texts) >= 2:
        legend.texts[0].set_text("Legitimate (False)")
        legend.texts[1].set_text("Fraud (True)")
    p8 = out_dir / "distribution_tx_count_24h_by_fraud.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p8)

    # 9. Censorship zone
    censored_df, _ = compute_censorship_zone_comparison(df_raw)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=censored_df,
        x="is_censorship_zone",
        y=TARGET_COLUMN,
        hue="is_censorship_zone",
        palette="Set2",
        errorbar=None,
        ax=ax,
    )
    ax.set(
        title="Fraud Rate Comparison: Mature Zone vs. Censorship Zone (Last 45 Days)",
        xlabel="In Censorship Zone (Risk of False Negatives)",
        ylabel="Observed Fraud Rate",
    )
    p9 = out_dir / "fraud_rate_censorship_zone.png"
    fig.tight_layout()
    fig.savefig(p9, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    # 10. Micro-to-macro pattern
    micro_df, _ = compute_micro_to_macro_stats(df_raw)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=micro_df,
        x="micro_to_macro_pattern",
        y=TARGET_COLUMN,
        hue="micro_to_macro_pattern",
        palette="Set2",
        errorbar=None,
        ax=ax,
    )
    ax.set(
        title="Fraud Rate by Micro-to-Macro Pattern (Card Testing)",
        xlabel="Micro-to-Macro Detected (True/False)",
        ylabel="Fraud Rate",
    )
    p10 = out_dir / "fraud_rate_micro_to_macro.png"
    fig.tight_layout()
    fig.savefig(p10, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p10)

    # 11. Impossible travel
    travel_df, _ = compute_impossible_travel_stats(df_raw)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=travel_df,
        x="impossible_travel",
        y=TARGET_COLUMN,
        hue="impossible_travel",
        palette="Set2",
        errorbar=None,
        ax=ax,
    )
    ax.set(
        title="Fraud Rate by Impossible Geographical Velocity",
        xlabel="Impossible Travel Detected (True/False)",
        ylabel="Fraud Rate",
    )
    p11 = out_dir / "fraud_rate_impossible_travel.png"
    fig.tight_layout()
    fig.savefig(p11, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p11)

    # 12. Shift x device x new device
    g_session = sns.catplot(
        data=prepared,
        x=COL_SHIFT,
        y=TARGET_COLUMN,
        hue=COL_IS_NEW_DEVICE,
        col=COL_DEVICE_TYPE,
        kind="bar",
        errorbar=None,
        height=4,
        aspect=1.1,
        palette="viridis",
    )
    g_session.set_axis_labels("Shift (Turno)", "Fraud Rate")
    g_session.fig.suptitle(
        "Fraud Rate by Shift, Device Type, and New Device Status", y=1.05
    )
    p12 = out_dir / "fraud_rate_shift_device.png"
    g_session.savefig(p12, dpi=300, bbox_inches="tight")
    plt.close(g_session.fig)
    saved.append(p12)

    # 13. Hourly autocorrelation
    acf_df = compute_hourly_acf(df_raw)
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.barplot(data=acf_df, x="lag_hours", y="acf", color="teal", ax=ax)
    ax.set(
        title="Hourly Fraud Rate Autocorrelation (Burst Effect Analysis)",
        xlabel="Lag (Hours)",
        ylabel="ACF",
    )
    p13 = out_dir / "hourly_fraud_autocorrelation.png"
    fig.tight_layout()
    fig.savefig(p13, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p13)

    # 14. Concept drift internal score
    monthly_prepared = prepared.assign(
        month_ym=prepared["datahora_transacao"].dt.strftime("%Y-%m")
    )
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.lineplot(
        data=monthly_prepared,
        x="month_ym",
        y=COL_INTERNAL_SCORE,
        hue=COL_TARGET_BOOL,
        marker="o",
        palette="coolwarm",
        ax=ax,
    )
    ax.set(
        title="Concept Drift Check: Mean Internal Score by Month and Class",
        xlabel="Month",
        ylabel="Mean Internal Score",
    )
    p14 = out_dir / "concept_drift_internal_score.png"
    fig.tight_layout()
    fig.savefig(p14, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p14)

    # 15. Data leakage audit KDE
    g_leak = sns.displot(
        data=prepared,
        x=COL_INTERNAL_SCORE,
        hue=COL_TARGET_BOOL,
        kind="kde",
        common_norm=False,
        palette="Set1",
        height=4,
        aspect=2,
    )
    g_leak.set(
        title="Data Leakage Audit: Internal Score Distribution by Fraud Class",
        xlabel="Internal Score",
        ylabel="Density",
    )
    p15 = out_dir / "data_leakage_audit_internal_score.png"
    g_leak.savefig(p15, dpi=300, bbox_inches="tight")
    plt.close(g_leak.fig)
    saved.append(p15)

    return saved
