# Fraud community analysis

This analysis examines credit card and merchant activity during **the year 2019**, using transactions from `fraudTrain.csv`. It uses weighted community detection to identify groups with concentrated fraudulent transaction activity.

## Graph and algorithms

The graph is an undirected bipartite network: nodes represent credit card holders and merchants, and each edge aggregates transactions between one card and one merchant. Edge features contain the total transaction amount (`weight`) and a binary fraud label (`label`), set to 1 if any transaction on that edge is labelled fraudulent.

Louvain and Leiden are community detection algorithms that consider edge weights when grouping connected nodes. Both use aggregated transaction amounts as weights here; the fraud labels are used afterwards to assess each community.

Community size means the number of nodes (cards plus merchants). Fraud percentage means the percentage of edges within a community labelled fraudulent, rather than the percentage of individual transactions. Edges crossing community boundaries are excluded from this percentage.

## Purpose

This analysis identifies closely related groups of cards and merchants whose internal connections have a high proportion of fraud label.
- **Investigate cards sharing the same transaction patterns.** Merchants targeted by the same group of card holders can indicate **compromised cards used by the same fraudster** following the same Fraud strategy. Shared shopping behaviour is an alternative explanation to investigate.
- **Detect potentially undiscovered fraud.** Transactions currently labelled non-fraudulent within communities with frequent fraud may warrant review to determine missed detection
- **Investigate possible collusion.** Card holders within communities with high levels of fraud warrant investigation for possible involvement in **collusive fraud**, while distinguishing willing participation from victims of card compromise.

### Actions
- **Prioritise investigation resources.** Assess fraud percentage alongside community size and the number of fraud-labelled edges so that a small group with a high percentage does not automatically outweigh a larger affected group.
- **Compare findings across algorithms.** Groups that recur under both Louvain and Leiden offer leads for further investigation; differences highlight sensitivity to how community boundaries are drawn.
- Identify merchant vulnerability that makes them susceptible to groups of fraudsters.

## 1. Community distributions

Each figure shows the distribution of community sizes and the distribution of fraud edge percentages.

| Louvain | Leiden |
| --- | --- |
| ![Louvain community distributions](images/louvain_community_distributions.png) | ![Leiden community distributions](images/leiden_community_distributions.png) |

## 2. Top 5 fraud communities

Communities are ranked by their fraud edge percentage. Each bar shows the percentage and the community size in nodes.

| Louvain | Leiden |
| --- | --- |
| ![Louvain top five fraud communities](images/louvain_top_5_fraud_communities.png) | ![Leiden top five fraud communities](images/leiden_top_5_fraud_communities.png) |

## 3. Highest fraud network diagram

Each diagram shows the community with the highest fraud edge percentage for that algorithm. Credit card nodes are green and merchant nodes orange. Fraud edges are red, other edges grey, and red node borders identify nodes connected to fraud edges.

| Louvain: community 4, 39.13% fraud edges | Leiden: community 6, 33.33% fraud edges |
| --- | --- |
| ![Louvain community 4 network](images/louvain_community_4_network.png) | ![Leiden community 6 network](images/leiden_community_6_network.png) |

