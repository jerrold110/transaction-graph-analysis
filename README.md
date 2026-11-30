# Transaction fraud analysis

Three approaches to detecting and investigating credit card transaction fraud:

[1_Fraud_community_detection](1_Fraud_community_detection/)
- Investigates groups of cards and merchants using weighted **Louvain and Leiden community detection** to detect several categories of fraud.

[2_Fraud_classification_decision_framework](2_Fraud_classification_decision_framework/)
- Uses transaction-history features with **logistic regression, random forest, and XGBoost**, then compares **threshold optimisation and Bayes minimum risk** model performance based on costs from accept, investigate, and reject decisions. Finally performs a sensitivity analysis to test validity of assumptions.

[3_Fraud_detection_gnn](3_Fraud_detection_gnn/)
- Engineers merchant-category features to handle high cardinality category data and trains **HinSAGE (heterogeneous GraphSAGE)** on a graph of cards, merchants, and transactions as an offline fraud detection model to intercept fraud transactions before fund settlement.

