# Graph neural networks for transaction fraud detection

This experiment combines merchant-category feature engineering with a supervised graph neural network classifier. The intended use is daily offline screening of accepted transactions before funds settle, giving investigators another opportunity to intercept fraud. The notebooks demonstrate the modelling approach; deployment and settlement integration remain future work.

- [Merchant categorical feature analysis](merchant_categorical_feature.ipynb): explores transaction categories, constructs `sale_type`, and tests its association with fraud.
- [Supervised classifier](1_supervised_clf.ipynb): prepares the graph, trains HinSAGE, and exports predictions-based evaluation results.

Figures and the results CSV are stored in [images](images/).

## References

- [Inductive Graph Representation Learning for fraud detection](https://www.sciencedirect.com/science/article/abs/pii/S0957417421017449).
- [Representation Learning on Large Non-Bipartite Transaction Networks using GraphSAGE](https://arxiv.org/pdf/2509.12255).

## Feature engineering

Merchant identifiers and category taxonomies can have high cardinality, making direct one-hot encoding expensive. This dataset separates `merchant` identifiers from the much smaller `category` vocabulary. We group the latter into a compact engineered feature called **`sale_type`** (the name used in the code):

| Sale type | Original categories |
| --- | --- |
| `net` | `shopping_net`, `misc_net`, `grocery_net` |
| `pos` | `grocery_pos`, `shopping_pos`, `misc_pos` |
| `other` | All remaining categories |

The classifier one-hot encodes these three groups. Merchant identities remain separate nodes in the graph, so their relationships are retained without one-hot encoding every merchant.

![Fraudulent and legitimate transaction counts by merchant category](images/transaction_counts_by_merchant_category.png)

![Fraud percentage by sale type](images/fraud_percentage_by_sale_type.png)

A Pearson chi-square test compares `sale_type` with fraud status:

- **H0:** Sale type and fraud status are independent; fraud rates are equal across the groups.
- **H1:** Sale type and fraud status are associated; at least one group has a different fraud rate.

The notebook reports a p-value that rounds to numerical zero and **Cramer's V = 0.055990**. At a significance level of 0.05, this provides evidence against independence: the observed differences in fraud rates are unlikely under the null hypothesis. The association is small despite its statistical significance. This supports retaining the mapping as a candidate feature, but does not establish causation or demonstrate a predictive improvement; that requires a comparison with and without the feature. Repeated transactions from the same cards and merchants also limit the test's independence assumption.

## Graph neural network classifier

We use GraphSAGE to learn transaction representations from node features and sampled neighbourhoods. Its spatial sampling-and-aggregation approach supports minibatch learning and inference for unseen nodes, motivating its use for a growing transaction graph. Sampling bounds neighbourhood computation without requiring a full-graph spectral decomposition; actual performance still depends on graph size and sampling settings. See [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216).

### Tripartite transaction graph

Following the graph design in [Inductive Graph Representation Learning for fraud detection](https://www.sciencedirect.com/science/article/abs/pii/S0957417421017449), the graph has three node types: credit cards, merchants, and transactions. Each transaction connects to its card and merchant. Transactions sharing either entity can therefore exchange information through two-hop neighbourhoods.

![Tripartite transaction graph from the reference paper](images/Graphsage_tripartite_transaction_graph.png)

Because the graph has different node and edge types, we use StellarGraph's [Heterogeneous GraphSAGE (HinSAGE)](https://stellargraph.readthedocs.io/en/stable/hinsage.html), which handles aggregation by relationship type. The paper's [experimental code](https://github.com/Charlesvandamme/Inductive-Graph-Representation-Learning-for-Fraud-Detection) is an additional implementation reference.

To address class imbalance, preprocessing retains all fraudulent transactions and randomly undersamples legitimate transactions without replacement. For simplicity, the data is undersampled to a target **2% fraud fraction before the chronological split**, so training, validation, and test sets all come from the undersampled data. Individual time windows may differ from exactly 2%. Validation and test data therefore do not preserve the original fraud prevalence, which changes prevalence-dependent measures such as precision and PR AUC relative to production traffic.

### HinSAGE model

Transaction nodes carry ten numerical features:

- Six timestamp components: year, month, day, hour, minute, and second.
- Transaction amount.
- Three one-hot indicators for `sale_type`.

Amount and time components are standardised using training-period statistics. Card and merchant nodes currently receive constant placeholder features. Identifiers and fraud labels are excluded from node features.

These features expose time, amount, and category information for neighbourhood aggregation. They relate conceptually to the transaction behaviour captured by the time-window RFM features in the [section 2 classification work](../2_Fradulent_transaction_classification_decision_framework/), but do not explicitly calculate recency, frequency, or monetary aggregates over windows.

The current retained configuration combines the paper's neighbour-sampling and layer-size settings with the following hyperparameters:

| Setting | Current value |
| --- | --- |
| Neighbours sampled per layer (`num_samples`) | `[2, 32]` |
| Hidden layer sizes | `[64, 64]` |
| Aggregator | Mean |
| Batch size | 128 |
| Optimiser | Adam, learning rate 0.0005 |
| Dropout | 0.1 |
| Kernel and bias L2 regularisation | 0.0001 |
| Maximum epochs | 80 |
| Random seed | 42 |
| Classification threshold | 0.5 |
| Fraud class weight | 5 (legitimate: 1) |
| Early stopping | Maximum validation PR AUC; patience 8; restore best weights |

Mean aggregation is a computationally simple way to summarise sampled neighbours. These settings are an experimental starting point rather than an established optimum.

### Temporal train-validation-test split

The notebook keeps data from February 1, 2019 onward. Its current invocation trains on the first **64 days**, validates on the next **16 days**, and evaluates the following **20 days**. The test window is **approximately one third of the training window** (20/64 = 31.25% by duration, not necessarily by transaction count). This follows the chronological evaluation idea illustrated in the reference paper, with window lengths configured for this experiment.

![Time-window train-test split from the reference paper](images/Graphsage_time_window_train_test_split.png)

Training uses the training-period graph. Validation uses the combined training and validation graph, excluding test transactions. Final predictions for both train and test transaction IDs use the combined graph containing both periods, without fraud labels as features. This represents batch scoring with the graph available at the end of the evaluation window; it does not yet enforce a separate graph snapshot for each day's settlement cutoff.

## Training and results

A sigmoid output produces a fraud score. Training minimises **binary cross-entropy**, `-[y log(p) + (1-y) log(1-p)]`, averaged across examples, with L2 penalties added to the training objective. It penalises confident incorrect predictions. Training uses fraud class weight 5 and runs for up to 80 epochs. Early stopping maximises validation PR AUC with patience 8 and restores the best weights. This run stopped at epoch 78 and restored epoch 70. Training loss is class-weighted; validation loss is unweighted.

![Training and validation loss](images/train_validation_loss.png)

The exported results use a **0.5 classification threshold** for accuracy, precision, recall, and F1. ROC AUC and PR AUC use the continuous scores across thresholds; PR AUC is calculated by trapezoidal integration of the precision-recall curve.

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Accuracy | 0.9752 | 0.9892 | 0.9862 |
| Precision | 0.5451 | 0.6420 | 0.6463 |
| Recall | 0.8393 | 0.8824 | 0.6490 |
| F1 | 0.6610 | 0.7432 | 0.6477 |
| ROC AUC | 0.9780 | 0.9831 | 0.9528 |
| PR AUC | 0.8422 | 0.8574 | 0.6873 |

![Train, validation and test performance](images/train_validation_test_metrics.png)

Source: [exported metrics CSV](images/train_validation_test_metrics.csv).

Test recall is **64.9%**, precision **64.6%**, and PR AUC **0.687** at classification threshold 0.5. About one third of flagged transactions are legitimate in this sampled evaluation set.

This was a **rough proof-of-concept experiment**, without systematic hyperparameter optimisation. The relatively long test window and the simplified undersampling of all three sets make this an exploratory evaluation rather than a production benchmark. Validation selects the stopping epoch independently of test labels, although the test results have been inspected during development.

Despite these limitations, the results are encouraging and show strong potential: at threshold 0.5, the model detects roughly two thirds of fraudulent transactions while maintaining 64.6% precision, with test ROC AUC of 0.953 and PR AUC of 0.687. These scores support further investigation; undersampling can make some evaluation measures more favourable, so they do not establish production performance.

Next steps are systematic hyperparameter optimisation, richer behavioural features, and evaluation on a fresh future holdout at the original fraud prevalence with daily graph snapshots.

The retained run's [epoch history](images/history.csv) and [configuration](images/configuration.json) accompany its plots and metrics in `images/`.

## Further work

[Representation Learning on Large Non-Bipartite Transaction Networks using GraphSAGE](https://arxiv.org/pdf/2509.12255) demonstrates unsupervised graph embeddings and their downstream use in money-mule detection. Inspired by this work, a future experiment could represent bank accounts as one node type, with transfers as edges, and train GraphSAGE using an unsupervised objective.

A related research direction for this heterogeneous card-merchant graph is to learn embeddings using carefully designed positive and negative pairs, then apply anomaly detection to transaction embeddings to investigate unfamiliar fraud patterns. Pair construction would need to respect node types, transaction timing, and plausible relationships. This is a proposed extension, and its ability to identify novel fraud would require separate validation.


