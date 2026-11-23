import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from pathlib import Path
import pandas as pd

df = pd.read_csv(filepath_or_buffer=(Path(__file__).resolve().parents[2] / "fraudTrain.csv"),
                index_col=0)
df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])

# Investigating the year of 2019
df = df[df['trans_date_trans_time'] < pd.to_datetime("2020-01-01")]
print(df.is_fraud.value_counts() / df.shape[0])
print(df.shape)

def build_graph_bipartite(df_input, graph_type=nx.Graph()):
    df = df_input.copy()
    # {cc_num_or_merchant: enumeration_id}
    # enumeration_id becomes the node id
    mapping = {x:node_id for node_id,x in enumerate(set(df["cc_num"].values.tolist() + df["merchant"].values.tolist()))}
    df["from"] = df["cc_num"].apply(lambda x: mapping[x])
    df["to"] = df["merchant"].apply(lambda x: mapping[x])
    df = df[['from', 'to', "amt", "is_fraud"]].groupby(['from', 'to']).agg({"is_fraud": "sum", "amt": "sum"}).reset_index()
    df["is_fraud"] = df["is_fraud"].apply(lambda x: 1 if x>0 else 0)

    name = graph_type.name
    
    G = nx.from_edgelist(df[["from", "to"]].values, create_using=graph_type)

    G.name = name

    # dictionary of edge tuple to value 
    
    # set bipartite attributes
    nx.set_node_attributes(G,{x:1 for x in df["from"].unique()}, "bipartite")
    nx.set_node_attributes(G,{x:2 for x in df["to"].unique()}, "bipartite")
    
    # set node attributes label, amt
    nx.set_edge_attributes(G, 
                       {(int(x["from"]), int(x["to"])):x["is_fraud"] for idx, x in df[["from","to","is_fraud"]].iterrows()}, 
                       "label")

    nx.set_edge_attributes(G, 
                       {(int(x["from"]), int(x["to"])):x["amt"] for idx, x in df[["from","to","amt"]].iterrows()}, 
                       "weight")
    return G


G_b = build_graph_bipartite(df, nx.Graph(name="Bipartite Undirect"))

from networkx.algorithms import bipartite
bipartite.is_bipartite(G_b) 

for G in [G_b]:
    num_fraud_edges = sum(
        1 for u, v, data in G.edges(data=True)
        if data.get('label') == 1
    )
    print(f"Num fraud edges in graph {G.name}")
    print(num_fraud_edges)


# Running Louvain and Leiden
import community
import igraph as ig
import leidenalg as la

def leiden_partition(G):
    # Preserve the original NetworkX node IDs
    nodes = list(G.nodes())

    # Create a mapping between NetworkX IDs and igraph indices
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}

    # Convert edges
    nx_edges = list(G.edges())

    edges = [
        (node_to_idx[u], node_to_idx[v])
        for u, v in nx_edges
    ]

    # Create igraph graph
    G_ig = ig.Graph(
        n=len(nodes),
        edges=edges,
        directed=False
    )

    # Transfer edge weights BEFORE running Leiden
    G_ig.es["weight"] = [
        G[u][v]["weight"]
        for u, v in nx_edges
    ]

    # Run Leiden community detection
    partition = la.find_partition(
        G_ig,
        la.ModularityVertexPartition,
        weights="weight",
        seed=1,
        n_iterations=-1
    )

    # Convert results into dictionary
    leiden_parts = {
        node: int(np.int64(community_id))
        for node, community_id in zip(nodes, partition.membership)
    }

    return leiden_parts

default_edge_color = 'gray'
default_node_color = '#407cc9'
credit_card_node_color = '#2ca02c'
enhanced_node_color = '#f5b042'
enhanced_edge_color = '#cc2f04'

# dictionary of Id: community
louvain_parts_b = community.best_partition(G_b, random_state=1, weight='weight')

def analyze_communities(G, parts, algorithm_name):
    """Plot community statistics, naming the algorithm that produced parts."""

    if not parts:
        print("Number of communities: 0")
        return

    print("Number of communities: " + str(len(set(parts.values()))))

    communities = pd.Series(parts)
    print(communities.value_counts().sort_values(ascending=False).head(15))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    communities.value_counts().plot.hist(
        bins=10, ax=axes[0], color=default_node_color, edgecolor="white"
    )
    axes[0].set_title(f"{algorithm_name}: Distribution of community sizes")
    axes[0].set_xlabel("Community size (number of nodes)")
    axes[0].set_ylabel("Number of communities")

    community_graphs = {}
    d = {}

    for x in communities.unique():
        tmp = nx.subgraph(G, communities[communities == x].index).copy()

        fraud_edges = sum(
            data.get("label") == 1 for _, _, data in tmp.edges(data=True)
        )

        ratio = (
            0 if tmp.number_of_edges() == 0
            else (fraud_edges / tmp.number_of_edges()) * 100
        )

        d[x] = ratio
        community_graphs[x] = tmp

    community_fraud_percentages = pd.Series(d)
    community_fraud_percentages.plot.hist(
        bins=np.linspace(0, 100, 11), ax=axes[1], color=enhanced_edge_color,
        edgecolor="white"
    )
    axes[1].set_title(f"{algorithm_name}: Distribution of fraud edge percentages")
    axes[1].set_xlabel("Fraud edges within community (%)")
    axes[1].set_ylabel("Number of communities")
    axes[1].set_xlim(0, 100)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(f"{algorithm_name} | Graph: {G.name}")
    fig.tight_layout()
    output_dir = Path(__file__).resolve().parent / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    algorithm_slug = "_".join(algorithm_name.lower().split())
    distribution_path = output_dir / f"{algorithm_slug}_community_distributions.png"
    fig.savefig(distribution_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {distribution_path}")

    community_fraud_sorted = (
        community_fraud_percentages.sort_values(ascending=False).head(15)
    )

    print("Community fraud edge percentage")
    print(community_fraud_sorted)

    top_five = community_fraud_sorted.head(5)
    top_fig, top_ax = plt.subplots(figsize=(10, 6))
    bars = top_ax.bar(
        [str(community_id) for community_id in top_five.index],
        top_five.values, color=enhanced_edge_color, edgecolor="white"
    )
    top_ax.bar_label(bars, labels=[
        f"{percentage:.2f}%\n{community_graphs[community_id].number_of_nodes()} nodes"
        for community_id, percentage in top_five.items()
    ], padding=5)
    top_ax.set_title(
        f"{algorithm_name} | Graph: {G.name}\n"
        "Top 5 communities by fraud edge percentage"
    )
    top_ax.set_xlabel("Community ID")
    top_ax.set_ylabel("Fraud edges within community (%)")
    top_ax.set_ylim(0, max(1, top_five.max() * 1.25))
    top_ax.set_axisbelow(True)
    top_ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    top_fig.tight_layout()
    top_path = output_dir / f"{algorithm_slug}_top_5_fraud_communities.png"
    top_fig.savefig(top_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {top_path}")

    group_id = community_fraud_sorted.index[0]

    network_fig = plt.figure(figsize=(10, 10))

    selected_graph = community_graphs[group_id]
    spring_pos = nx.spring_layout(selected_graph, seed=1)

    plt.axis("off")

    edge_colors = [
        enhanced_edge_color if data.get("label") == 1 else default_edge_color
        for _, _, data in selected_graph.edges(data=True)
    ]
    fraud_nodes = {
        node
        for u, v, data in selected_graph.edges(data=True)
        if data.get("label") == 1
        for node in (u, v)
    }
    node_colors = [
        enhanced_node_color if data.get("bipartite") == 2 else credit_card_node_color
        for _, data in selected_graph.nodes(data=True)
    ]
    node_border_colors = [
        enhanced_edge_color if node in fraud_nodes else "none"
        for node in selected_graph.nodes()
    ]

    nx.draw_networkx(
        selected_graph,
        pos=spring_pos,
        node_color=node_colors,
        edgecolors=node_border_colors,
        linewidths=0.8,
        edge_color=edge_colors,
        with_labels=False,
        node_size=25,
    )

    plt.title(
        f"{algorithm_name} | Graph: {G.name} ===> Community: {group_id}\n"
        f"Highest fraud edge percentage: {d[group_id]:.2f}%"
    )

    plt.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=credit_card_node_color,
               label="Credit card"),
        Line2D([], [], marker="o", linestyle="none", color=enhanced_node_color,
               label="Merchant"),
        Line2D([], [], color=default_edge_color, label="Non-fraud edge"),
        Line2D([], [], color=enhanced_edge_color, label="Fraud edge"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=enhanced_edge_color, label="Node incident to fraud edge"),
    ], loc="best")

    network_path = output_dir / f"{algorithm_slug}_community_{group_id}_network.png"
    network_fig.savefig(network_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {network_path}")
    plt.close(fig)
    plt.close(top_fig)
    plt.close(network_fig)


if __name__ == "__main__":
    analyze_communities(G_b, louvain_parts_b, "Louvain")
    leiden_parts_b = leiden_partition(G_b)
    analyze_communities(G_b, leiden_parts_b, "Leiden")
