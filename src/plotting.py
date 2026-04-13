"""
Plotting functions for the SVD polarization analysis.

Author: Elkin Angulo
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns



def compute_binned_analysis(trend_result, n_bins, method="qcut"):
    """
    Compute binned relative frequencies of controversial status.
    """
    if method == "qcut":
        binned = pd.qcut(
            trend_result["embedding_dimension_slope"],
            q=n_bins,
            duplicates="drop",
        )
    else:
        binned = pd.cut(
            trend_result["embedding_dimension_slope"],
            bins=n_bins,
            duplicates="drop",
        )

    freq = pd.crosstab(binned, trend_result["controversial"])
    freq = freq.reindex(columns=[False, True], fill_value=0)

    relative = freq.div(freq.sum(axis=0).replace(0, np.nan), axis=1)
    relative["difference"] = relative[True] - relative[False]

    return freq, relative



def plot_kde_complete_axis(trend_result, output_path):
    """
    KDE plot of embedding_dimension_slope by controversial status.
    """
    plt.figure(figsize=(8, 6))

    sns.kdeplot(
        data=trend_result[trend_result["controversial"]],
        x="embedding_dimension_slope",
        fill=True,
        label="Controversial",
        color='#1f77b4'
    )

    sns.kdeplot(
        data=trend_result[~trend_result["controversial"]],
        x="embedding_dimension_slope",
        fill=True,
        label="No Controversial",
        color='#ff7f0e'
    )

    plt.title(
        "Distribución de la Pendiente de la Dimensión de Embedding "
        "según el Estado Controversial"
    )
    plt.xlabel("Pendiente de la Dimensión de Embedding")
    plt.ylabel("Densidad")
    plt.legend()
    plt.tight_layout()

    out = pathlib.Path(output_path) / "kde_complete_axis.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_difference_bar_charts(trend_result, output_path, bin_sizes=None):
    """
    Bar chart of relative-probability difference per bin.
    """
    if bin_sizes is None:
        bin_sizes = [5, 8, 12, 24]

    out_dir = pathlib.Path(output_path)

    for n_bins in bin_sizes:
        try:
            _, relative = compute_binned_analysis(
                trend_result, n_bins, method="cut"
            )
        except ValueError:
            print(
                f"Skipping cut with {n_bins} bins (not enough unique values)."
            )
            continue

        colors = [
            '#1f77b4' if x > 0 else '#ff7f0e'
            for x in relative["difference"]
        ]

        fig, ax = plt.subplots(figsize=(12, 6))

        relative["difference"].plot(
            kind="bar",
            ax=ax,
            color=colors
        )

        ax.axhline(0)
        ax.set_ylabel("Diferencia de probabilidad")
        ax.set_xlabel("Bin de slope")
        ax.set_title(f"Diferencia relativa por intervalos ({n_bins} bins)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        out = out_dir / f"{n_bins}bins_variable.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")


def plot_difference_bar_charts_qcut(trend_result, output_path, bin_sizes=None):
    """
    Bar chart of relative-probability difference per bin using quantile bins.
    """
    if bin_sizes is None:
        bin_sizes = [5, 8, 12, 24]

    out_dir = pathlib.Path(output_path)

    for n_bins in bin_sizes:
        try:
            _, relative = compute_binned_analysis(
                trend_result, n_bins, method="qcut"
            )
        except ValueError:
            print(
                f"Skipping qcut with {n_bins} bins (not enough unique values)."
            )
            continue

        colors = [
            '#1f77b4' if x > 0 else '#ff7f0e'
            for x in relative["difference"]
        ]

        fig, ax = plt.subplots(figsize=(12, 6))

        relative["difference"].plot(
            kind="bar",
            ax=ax,
            color=colors
        )

        ax.axhline(0)
        ax.set_ylabel("Diferencia de probabilidad")
        ax.set_xlabel("Bin de slope")
        ax.set_title(f"Diferencia relativa por intervalos ({n_bins} bins)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        out = out_dir / f"{n_bins}bins_fixed.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")



def generate_all_plots(trend_result, output_path):
    """Run every plotting function and save all figures."""
    out = pathlib.Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    plot_kde_complete_axis(trend_result, out)
    plot_difference_bar_charts(trend_result, out)
    plot_difference_bar_charts_qcut(trend_result, out)
