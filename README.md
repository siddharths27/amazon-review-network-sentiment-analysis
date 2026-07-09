# Amazon Review Network & Sentiment Analysis

A dual-pipeline machine learning project that combines text-based sentiment analysis with social network analysis to predict customer satisfaction in Amazon product reviews.

## Research Question
Can combining reviewer network structure with sentiment features improve the prediction of customer satisfaction, compared to using text features alone?

## Dataset
Amazon Reviews 2023 — Software category (McAuley-Lab, HuggingFace)
- 50,000 reviews collected, 39,719 retained after filtering
- 29,914 positive (4-5 stars) | 9,805 negative (1-2 stars)

## Methodology

### Pipeline A — Text Analysis
- Text preprocessing: lowercase, stopword removal, lemmatization (NLTK)
- VADER sentiment scoring (pos, neg, neutral, compound)
- TF-IDF vectorization (5,000 features, min_df=5)

### Pipeline B — Network Analysis
- Co-reviewer graph: edge between two reviewers who reviewed the same product
- 3,774 nodes | 308,806 edges | avg degree 163.65
- Centrality: degree, betweenness (k=500), PageRank (α=0.85)

### Classification
Three conditions: text only | network only | combined
Two classifiers: Logistic Regression | Random Forest

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| LR — Text only | 0.879 | 0.955 | 0.881 | 0.917 |
| LR — Network only | 0.430 | 0.765 | 0.351 | 0.482 |
| LR — Combined | 0.878 | 0.954 | 0.881 | 0.916 |
| RF — Text only | 0.877 | 0.909 | 0.931 | 0.920 |
| RF — Network only | 0.565 | 0.867 | 0.500 | 0.634 |
| RF — Combined | 0.880 | 0.905 | 0.939 | **0.922** |

Best model: Random Forest Combined — F1 0.922

## Key Findings
- Text features dominate predictive performance across both classifiers
- Network features alone perform poorly, but add a marginal signal when combined
- VADER compound score is the single most important feature
- Co-reviewer graph shows scale-free properties (power-law degree distribution)

## Tools
Python · NetworkX · scikit-learn · NLTK · VADER · pandas · matplotlib

## References
- Pang & Lee (2008) — Opinion Mining and Sentiment Analysis
- Hu & Liu (2004) — Mining and Summarising Customer Reviews
- McAuley & Leskovec (2013) — Hidden Factors and Hidden Topics
- Barabási & Albert (1999) — Emergence of Scaling in Random Networks
