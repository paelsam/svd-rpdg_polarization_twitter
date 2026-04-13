"""
Main script to reproduce the polarization analysis results.

Author: Elkin Angulo
"""

import pathlib

import pandas as pd

from src.graph_analysis import get_name_variants, summarize_graphs
from src.trend_analysis import process_trend_data
from src.plotting import generate_all_plots


DATA_PATH = "./data/TwitterNetworks/"
OUTPUT_PATH = "./output/"
IMG_PATH = "./output/img/"


def main():
    pathlib.Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

    DATA_FILES = sorted(pathlib.Path(DATA_PATH).glob("*.edgelist"))

    # Get name variants
    name_variants = get_name_variants(DATA_FILES)
    print(f"Found {len(name_variants)} topic groups with multiple variants")

    # Verify if there is a graphs_summary_metrics.csv file and load it if it exists
    summary_file = pathlib.Path(OUTPUT_PATH) / "graphs_summary_metrics.csv"
    if not summary_file.exists():
        # Process graphs and compute summary metrics
        print("\nProcessing graphs...")
        graphs_summary_df = summarize_graphs(name_variants, data_path=DATA_PATH)

        # Save the summary to a CSV file
        graphs_summary_df.to_csv(pathlib.Path(OUTPUT_PATH) / "graphs_summary_metrics.csv", index=False)
        print(f"\nSaved graph summary metrics to {OUTPUT_PATH}graphs_summary_metrics.csv")


    print(f"\nLoading existing graph summary metrics from {summary_file}...")
    graphs_summary_df = pd.read_csv(summary_file)

    # Load and process trend data
    print("\nProcessing trend data...")
    trend_result = process_trend_data(graphs_summary_df)

    # Save trend results
    trend_result.to_csv(pathlib.Path(OUTPUT_PATH) / "graph_metrics_with_slope.csv", index=False)
    print(f"Saved trend results to {OUTPUT_PATH}graph_metrics_with_slope.csv")
    trend_result["controversial"] = trend_result["controversial"].map({"1": True, "0": False})

    # Filter controversial graphs
    print("\nFiltering controversial graphs...")
    negative_slope_true = trend_result[(trend_result["embedding_dimension_slope"] < 0) & trend_result["controversial"]]
    print(f"Number of controversial graphs with negative slope: {len(negative_slope_true)}")

    # Generate all plots (replicates every plotting cell from the notebook)
    print("\nGenerating plots...")
    generate_all_plots(trend_result, IMG_PATH)
    print("All plots saved successfully.")


if __name__ == "__main__":
    main()
