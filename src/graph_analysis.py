"""
Graph processing and analysis utilities.

Author: Elkin Angulo
"""

import pathlib

import networkx as nx
import pandas as pd

from src.svd_utils import truncated_svd, embedding_dimension


def get_name_variants(data_files: list) -> dict[str, list[str]]:
    """Extract name variants from edgelist files."""
    import re

    unique_names = set()
    for file in data_files:
        match = re.match(r"(.*?)(?:_p[123])?\.edgelist", file.name)
        if match:
            unique_names.add(match.group(1))

    name_variants = {name: [] for name in unique_names}
    for file in data_files:
        name_variant = file.stem.split('_')
        name_variants[name_variant[0]].append(name_variant[1])

    # Filter names to only those that have more than one variant
    name_variants = {name: variants for name, variants in name_variants.items() if len(variants) > 1}
    return name_variants


def summarize_graphs(name_variants: dict[str, list[str]], data_path: str = "./data/TwitterNetworks/") -> pd.DataFrame:
    """Process graphs and compute summary metrics."""
    # print(pathlib.Path(data_path).parent)
    network_info = pd.read_csv(pathlib.Path(data_path) / "network_info.csv")
    graphs_summary = []

    for name, variants in name_variants.items():
        info_rows = network_info[network_info['file_name'].str.contains(name)]
        controversial_list = info_rows['controversial'].tolist()
        single_hashtag_list = info_rows['single_hashtag'].tolist()

        for i, variant in enumerate(variants):
            graph_key = f"{name}_{variant}"
            df = pd.read_csv(pathlib.Path(data_path) / f"{graph_key}.edgelist")
            graph = nx.from_pandas_edgelist(
                df,
                source='retweeter',
                target='retweeted',
                edge_attr='weight',
                create_using=nx.DiGraph() # type: ignore
            )  # type: ignore

            # Set all edge weights to 1 
            nx.set_edge_attributes(graph, 1, "weight")  # type: ignore

            summary = {
                "name": name,
                "variant": variant,
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "controversial": controversial_list[i] if i < len(controversial_list) else None,
                "single_hashtag": single_hashtag_list[i] if i < len(single_hashtag_list) else None,
            }

            print(f"Processing theme: {name}, variant: {variant}")

            A = nx.to_numpy_array(graph)
            singular_values = truncated_svd(A)
            d_hat = embedding_dimension(singular_values)
            summary["embedding_dimension"] = d_hat

            graphs_summary.append(summary)

    return pd.DataFrame(graphs_summary)
