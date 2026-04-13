# Embedding dimension and controversy in retweet networks: Analysis of the SVD-RDPG model of the 2019 Finnish parliamentary elections
The data and scripts for *Embedding dimension and controversy in retweet networks: Analysis of the SVD-RDPG model of the 2019 Finnish parliamentary elections*-paper.

## Data

The folder `data/TwitterNetworks` contains 183 topic endorsement networks in `.edgelist` format, inferred from retweet interactions during the 2019 Finnish parliamentary elections. Nodes correspond to anonymized accounts and directed ties represent endorsement through retweets.

For the analyses in this repository, the graph data are processed as follows:

1. Networks are grouped by topic name and temporal variants (`p1`, `p2`, `p3`).
2. Only topics with at least two temporal variants are included in trend estimation.
3. Edge weights are binarized (all retained ties are set to weight 1) to focus on structural topology. Adapts them to the RDPG model.
4. Metadata from `network_info.csv` are merged to recover documented labels such as controversy and hashtag type.
5. For each graph, node/edge counts and embedding dimension estimates are computed before slope analysis across temporal variants.

## Scripts

*main.py*: runs the full pipeline, from graph summarization to slope estimation and plot generation.

*src/graph_analysis.py*: loads `.edgelist` files, builds directed graphs, merges metadata, and computes per-graph summary statistics.

*src/svd_utils.py*: SVD-based routines and profile-likelihood estimation of embedding dimension.

*src/trend_analysis.py*: aggregates temporal variants and computes embedding-dimension slopes by topic.

*src/plotting.py*: generates the output figures used to inspect controversial vs. non-controversial trends.

## Execution

You can run the project in two ways:

1. Using a virtual environment and `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

2. Using `uv`

```bash
uv sync
uv run main.py
```

## References
<a id="1">[1]</a>
Chen, Ted Hsuan Yun ; Salloum, Ali ; Gronow, Antti ; Ylä-Anttila, Tuomas ; Kivelä, Mikko. / Polarization of climate politics results from partisan sorting : Evidence from Finnish Twittersphere. In: Global Environmental Change. 2021 ; Vol. 71. (https://doi.org/10.1016/j.gloenvcha.2021.102348)
