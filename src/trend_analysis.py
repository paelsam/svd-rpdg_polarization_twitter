"""
Trend analysis and data processing utilities.

Author: Elkin Angulo
"""

import numpy as np
import pandas as pd


def process_trend_data(graphs_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Process graph summary data to compute trends and slopes."""
    graphs_summary_df["variant"] = pd.Categorical(
        graphs_summary_df["variant"], categories=["p1", "p2", "p3"], ordered=True
    )

    graphs_summary_df = graphs_summary_df.sort_values(["name", "variant"])

    graphs_summary_df["single_hashtag"] = graphs_summary_df["single_hashtag"].astype(
        str
    )
    graphs_summary_df = graphs_summary_df.sort_values(
        ["name", "single_hashtag"], ascending=[True, False]
    )

    trend_result = (
        graphs_summary_df.groupby("name", sort=False)
        .agg(
            variants=("variant", lambda x: ";".join(x.astype(str).tolist())),
            controversial=("controversial", lambda x: str(x.iloc[0])),
            nodes=("nodes", lambda x: ";".join(x.astype(str).tolist())),
            edges=("edges", lambda x: ";".join(x.astype(str).tolist())),
            embedding_dimension=(
                "embedding_dimension",
                lambda x: ";".join(x.astype(str).tolist()),
            ),
        )
        .reset_index()
    )

    # Filter to only themes with more or equal than 2 variants
    variant_counts = graphs_summary_df.groupby("name")["variant"].nunique()
    trend_result = trend_result[
        trend_result["name"].isin(variant_counts[variant_counts >= 2].index)
    ]

    trend_result.reset_index(drop=True, inplace=True)

    def calculate_slope(name):
        subset = graphs_summary_df[graphs_summary_df["name"] == name]
        y = subset["embedding_dimension"].values
        x = np.arange(len(y))
        if len(x) < 2:
            return np.nan
        slope, _ = np.polyfit(x, y, 1)
        return slope

    trend_result["embedding_dimension_slope"] = trend_result["name"].apply(
        calculate_slope
    )
    trend_result["controversial_numbers"] = trend_result["controversial"].apply(
        lambda x: 1 if int(x) else 2
    )

    return trend_result
