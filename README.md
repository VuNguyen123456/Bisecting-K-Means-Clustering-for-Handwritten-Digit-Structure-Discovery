# SplitVision: Bisecting K-Means for Image Clustering Analysis

## Overview

SplitVision is an unsupervised machine learning project focused on discovering structure in high-dimensional image data using a custom implementation of the Bisecting K-Means algorithm.

The dataset consists of 10,740 handwritten digit images (0–9), each represented as a flattened 784-dimensional vector derived from 28×28 grayscale pixel grids.

The goal is to cluster images into meaningful groups without labels and analyze how different algorithmic choices affect clustering quality.

---

## Problem Context

Unlike supervised learning, this task has no ground truth labels during training. The challenge is to:

- Group visually similar digits together
- Identify meaningful structure in pixel space
- Evaluate clustering quality using internal metrics only

Each image is represented as:
- 784 pixel intensity values in range [0, 255]
- Flattened from 28×28 grayscale images

---

## Core Method: Bisecting K-Means

The project implements Bisecting K-Means from scratch.

### Algorithm Overview

1. Start with all data in one cluster
2. Repeatedly select one cluster to split
3. Apply standard K-Means (k = 2) to split the selected cluster
4. Replace the selected cluster with the two resulting subclusters
5. Repeat until K clusters are formed

---

## Cluster Selection Strategies

Two strategies are implemented and compared:

### 1. Largest SSE (Sum of Squared Errors)
- Select the cluster with highest internal variance
- Encourages splitting “messy” clusters first

### 2. Largest Cluster Size
- Select the cluster with the most points
- Encourages balancing cluster sizes

---

## Data Preprocessing

Raw pixel values are high-dimensional and noisy, so preprocessing is critical.

Techniques explored include:

- Feature scaling / normalization
- Dimensionality reduction:
  - PCA (Principal Component Analysis)
- Optional image smoothing / variance reduction
- Flattened vector standardization

These steps improve:
- Cluster separation
- Computational efficiency
- Stability of K-Means convergence

---

## Internal Evaluation Metrics

Since no labels are available, clustering quality is evaluated using internal metrics:

### Silhouette Coefficient
Measures how well-separated clusters are.

- Combines:
  - Intra-cluster compactness (a)
  - Nearest-cluster separation (b)

Higher values indicate better clustering.

---

### Davies–Bouldin Index
Measures cluster similarity and overlap.

- Lower values indicate better clustering
- Penalizes clusters that are close or spread out

---

### SSE (Inertia)
- Computed via K-Means inertia values
- Measures total within-cluster variance
- Lower is better

---

## Experimental Setup

The system evaluates clustering behavior across:

- K values: 2 → 20 (step of 2)
- Two selection strategies:
  - Largest SSE
  - Largest cluster size
- Baseline comparison:
  - Standard K-Means (K = 10)

Each configuration is evaluated using:
- SSE
- Silhouette score
- Davies–Bouldin index

---

## Key Observations

### Impact of Cluster Selection Strategy

- SSE-based selection tends to improve compactness early
- Size-based selection produces more balanced clusters but weaker separation

### Effect of Dimensionality Reduction

- PCA significantly improves clustering stability
- Raw pixel space leads to noisy and inconsistent splits
- Lower-dimensional embeddings improve silhouette scores

### Metric Behavior

- SSE decreases monotonically with increasing K
- Silhouette peaks at intermediate K values
- Davies–Bouldin often aligns inversely with silhouette trends

---

## Comparison with Standard K-Means

Bisecting K-Means generally:

- Produces more structured hierarchical partitions
- Achieves better internal cohesion in many runs
- Is more sensitive to cluster selection strategy

Standard K-Means:

- Faster
- Less stable in high-dimensional image space
- More sensitive to initialization

---

## System Pipeline

### 1. Input Processing
- Load 784-dimensional image vectors
- Normalize pixel intensities

### 2. Dimensionality Reduction
- Apply PCA for feature compression
- Retain variance-based components

### 3. Bisecting Clustering
- Initialize single cluster
- Iteratively split using K-Means (k=2)
- Select cluster based on strategy

### 4. Evaluation
- Compute SSE, Silhouette, Davies–Bouldin
- Track metrics across K values

### 5. Output Generation
- Assign final cluster labels (1–K)
- Export clustering file for evaluation

---

## Tech Stack

- Python
- NumPy
- scikit-learn (KMeans only)
- Matplotlib / Seaborn (visualization)
- PCA (sklearn.decomposition)

---


---

## Key Insights

This project demonstrates that clustering performance on image data is heavily influenced by:

- Feature representation (raw pixels vs PCA space)
- Cluster selection strategy in hierarchical clustering
- Choice of internal evaluation metric
- Initialization sensitivity in K-Means-based methods

Bisecting K-Means provides a more controlled clustering growth process compared to flat K-Means, especially in high-dimensional image domains.

---

## Future Work

- Replace PCA with learned embeddings (autoencoders)
- Experiment with spectral clustering
- Add hierarchical dendrogram visualization
- Explore CNN-based feature extraction before clustering
