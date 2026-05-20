# Generated from: hw3.ipynb
# Converted at: 2026-04-28T19:24:35.005Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# importing
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# ### Final preprocessing


# Preprocessing:
data = pd.read_csv('data.txt', header=None)
X = data.values # into numpy array so .fit_transform doesn't warn and divde by 255 smoother

# Cannot do selectKNest because there are no labels to score the features
# No VarianceThreshold because this is not text, so it looks at each pixel independently and doesn't know how pixel related to each other, which is important for images because often important pixel are next to each otehr
# Do PCA because it doesn't need labels

# Normalize before PCA because it is highly sensitive to the scale and variance of the input features
X_scaled = X / 255.0 # Making a large number not dominate

# PCA: reduce 784 into 40 dimensions
pca = PCA(n_components=40, random_state=42)
X_pca = pca.fit_transform(X_scaled)

tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
X_tsne = tsne.fit_transform(X_pca)

# ### Try out preprocessing


from sklearn.manifold import TSNE

# normalize
X_scaled = X / 255.0

# PCA first
pca = PCA(n_components=40, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# t-SNE
print("Running t-SNE")
tsne = TSNE(n_components=2, random_state=42, 
            perplexity=30, max_iter=1000)  # ← n_iter → max_iter
X_tsne = tsne.fit_transform(X_pca)

# quick KMeans test
km = KMeans(n_clusters=10, random_state=42, n_init=10)
km.fit(X_tsne)
labels = km.labels_ + 1

sil = compute_silhouette(X_tsne, labels)
db  = compute_davies_bouldin(X_tsne, labels)
print(f"PCA(40) + t-SNE => Silhouette={sil:.4f}, DB={db:.4f}")
print(f"PCA(40) only    => Silhouette=0.1200,   DB=2.0807")

results_tsne_dims = []

for n_tsne in [2, 3]:
    print(f"Testing t-SNE n_components={n_tsne}...")
    
    # PCA locked at 20
    pca = PCA(n_components=20, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # t-SNE with different output dims
    tsne = TSNE(n_components=n_tsne, random_state=42,
                perplexity=30, max_iter=1000)
    X_tsne = tsne.fit_transform(X_pca)
    
    # quick KMeans test
    km = KMeans(n_clusters=10, random_state=42, n_init=10)
    km.fit(X_tsne)
    labels = km.labels_ + 1
    
    sil = compute_silhouette(X_tsne, labels)
    db  = compute_davies_bouldin(X_tsne, labels)
    
    results_tsne_dims.append({
        't-SNE dims' : n_tsne,
        'Silhouette' : sil,
        'DB'         : db
    })
    print(f"  n={n_tsne} => Silhouette={sil:.4f}, DB={db:.4f}")

df_dims = pd.DataFrame(results_tsne_dims)
print("\nFull Results:")
print(df_dims.to_string(index=False))

pca_values = [35, 38, 40, 42, 45]
results_pca = []

# normalize once
X_scaled = X / 255.0

for n in pca_values:
    print(f"\nRunning PCA({n}) + t-SNE + Bisecting KMeans...")

    # PCA
    pca = PCA(n_components=n, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # t-SNE
    tsne = TSNE(n_components=2, random_state=42,
                perplexity=30, max_iter=1000)
    X_tsne = tsne.fit_transform(X_pca)

    global_centroid = np.mean(X_tsne, axis=0)
    diffs = X_tsne - global_centroid
    distances = np.sqrt(np.sum(diffs**2, axis=1))

    threshold = np.mean(distances) + 3 * np.std(distances)

    clean_mask   = distances <= threshold
    outlier_mask = distances > threshold

    X_clean         = X_tsne[clean_mask]
    X_outliers      = X_tsne[outlier_mask]
    clean_indices   = np.where(clean_mask)[0]
    outlier_indices = np.where(outlier_mask)[0]

    labels_clean, total_sse, clusters = bisecting_kmeans_sse(
        X_clean, K=10, random_state=42
    )

    final_labels = reassign_outliers(
        X_tsne, X_outliers, outlier_indices,
        clean_indices, labels_clean, clusters
    )

    sil = compute_silhouette(X_tsne, final_labels)
    db  = compute_davies_bouldin(X_tsne, final_labels)

    results_pca.append({
        "PCA_dim": n,
        "SSE": total_sse,
        "Silhouette": sil,
        "Davies-Bouldin": db
    })

    print(f"PCA({n}) => SSE={total_sse:.1f}, Sil={sil:.4f}, DB={db:.4f}")

df_pca = pd.DataFrame(results_pca)
print(df_pca)

# PCA = 40
pca = PCA(n_components=40, random_state=42)
X_pca = pca.fit_transform(X / 255.0)

tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
X_tsne = tsne.fit_transform(X_pca)

center = np.mean(X_tsne, axis=0)
dists  = np.sqrt(np.sum((X_tsne - center)**2, axis=1))
thresh = np.mean(dists) + 3*np.std(dists)

clean_mask = dists <= thresh
outlier_mask = ~clean_mask

X_clean = X_tsne[clean_mask]
X_outliers = X_tsne[outlier_mask]

clean_idx = np.where(clean_mask)[0]
outlier_idx = np.where(outlier_mask)[0]

# clustering
labels_clean, sse_out, clusters = bisecting_kmeans_sse(X_clean, 10)

# reassign
final_labels_out = reassign_outliers(
    X_tsne, X_outliers, outlier_idx,
    clean_idx, labels_clean, clusters
)

# metrics
sil_out = compute_silhouette(X_tsne, final_labels_out)
db_out  = compute_davies_bouldin(X_tsne, final_labels_out)

print("WITH outlier handling:")
print(sse_out, sil_out, db_out)



labels_no, sse_no, clusters_no = bisecting_kmeans_sse(X_tsne, 10)

sil_no = compute_silhouette(X_tsne, labels_no)
db_no  = compute_davies_bouldin(X_tsne, labels_no)

print("\nWITHOUT outlier handling:")
print(sse_no, sil_no, db_no)

# ### Removing outlier


# Removing outlier:
# Detect them via global centroid:
global_centroid = np.mean(X_tsne, axis=0) # anverage of all 10740 points
# Find every distance of each point from that center for each image
diffs = X_tsne - global_centroid
distances = np.sqrt(np.sum(diffs**2, axis=1))

# Threshold of being an outlier:
mean_dist = np.mean(distances)
std_dist  = np.std(distances)
threshold = mean_dist + 3 * std_dist

# Separate the outliers with normal (using True/False array)
clean_mask   = distances <= threshold     # True = normal point
outlier_mask = distances >  threshold     # True = outlier

X_clean          = X_tsne[clean_mask]   # only keep true => clean stuff
X_outliers       = X_tsne[outlier_mask] # only keep the outlier stuff

# Save original indices so we can assign labels later in the correct index
clean_indices    = np.where(clean_mask)[0]
outlier_indices  = np.where(outlier_mask)[0]

# ### 1. SSE approach


# Actually get SSE of a cluster
def compute_sse(points):
    km = KMeans(n_clusters=1, n_init=1)
    km.fit(points)
    return km.inertia_
    
# Bisect the thing 
def bisecting_kmeans_sse(X, K, random_state=42):
    # Everything is in 1 big cluster before anything happened
    clusters = [{
        'points'  : X,                    # data
        'indices' : np.arange(len(X)),    # index at each point of data
        'sse'     : compute_sse(X)        # SSE of data
    }]

    # Loop until we have K clusters (which is 10 for this assignment)
    while len(clusters) < K:
        # Pick cluster to split (only 1 at the start) using see method
        idx = np.argmax([c['sse'] for c in clusters])  # largest SSE
        chosen = clusters.pop(idx)  # chose this cluster to do K mean centroid on 

        # Split choosen cluster
        km = KMeans(n_clusters=2, random_state=random_state, n_init=10)
        km.fit(chosen['points'])
        labels = km.labels_ # Assigned centroid

        # Empty cluster check
        # if all points went to one cluster, force a split
        if len(np.unique(labels)) < 2:
            # find point furthest from centroid
            centroid = np.mean(chosen['points'], axis=0)
            diffs    = chosen['points'] - centroid
            dists    = np.sqrt(np.sum(diffs**2, axis=1))
            furthest = np.argmax(dists)
            # force that point into cluster 1
            labels[furthest] = 1
            
        # Make 2 new cluster from the split
        for label in [0, 1]:
            mask = (labels == label)
            pts  = chosen['points'][mask]
            idxs = chosen['indices'][mask]
            clusters.append({
                'points'  : pts,
                'indices' : idxs,
                'sse'     : compute_sse(pts)  # SSE of new cluster
            })

    # Build the final label array
    final_labels = np.zeros(len(X), dtype=int)
    for cluster_id, c in enumerate(clusters):
        final_labels[c['indices']] = cluster_id + 1  # 1-indexed

    total_sse = sum(c['sse'] for c in clusters)

    return final_labels, total_sse, clusters

# final_labels_sse, total_sse_sse, clusters_sse = bisecting_kmeans_sse(X_clean, K, random_state=42)

# Plot all three internal measures (SSE, Silhouette Coefficient, Davies-Bouldin
# Index)


# for n in [5, 8, 10, 12, 15, 18, 20]:
#     pca = PCA(n_components=n, random_state=42)
#     X_pca_test = pca.fit_transform(X_scaled)
    
#     km = KMeans(n_clusters=10, random_state=42, n_init=10)
#     km.fit(X_pca_test)
#     labels = km.labels_ + 1
    
#     sil = compute_silhouette(X_pca_test, labels)
#     db  = compute_davies_bouldin(X_pca_test, labels)
#     var = pca.explained_variance_ratio_.sum()
#     print(f"n={n:2d} → Silhouette={sil:.4f}, DB={db:.4f}, variance={var:.2%}")

# for n in [2, 3, 4, 5, 6, 7, 8]:
#     pca = PCA(n_components=n, random_state=42)
#     X_pca_test = pca.fit_transform(X_scaled)
    
#     km = KMeans(n_clusters=10, random_state=42, n_init=10)
#     km.fit(X_pca_test)
#     labels = km.labels_ + 1
    
#     sil = compute_silhouette(X_pca_test, labels)
#     db  = compute_davies_bouldin(X_pca_test, labels)
#     var = pca.explained_variance_ratio_.sum()
#     print(f"n={n:2d} → Silhouette={sil:.4f}, DB={db:.4f}, variance={var:.2%}")

# for n in range(15,26):
#     pca = PCA(n_components=n, random_state=42)
#     X_pca_test = pca.fit_transform(X_scaled)
#     km = KMeans(n_clusters=10, random_state=42, n_init=10)
#     km.fit(X_pca_test)
#     labels = km.labels_ + 1
#     sil = compute_silhouette(X_pca_test, labels)
#     db  = compute_davies_bouldin(X_pca_test, labels)
#     var = pca.explained_variance_ratio_.sum()
#     print(f"n={n:2d} → Silhouette={sil:.4f}, DB={db:.4f}, variance={var:.2%}")

# Plot all three internal measures (SSE, Silhouette Coefficient, Davies-Bouldin 
# Index) on separate graphs, with K on the x-axis and the measure on the y-axis, 
# for K = 2, 4, 6, 8, 10, 12, 14, 16, 18, 20. Use your largest-SSE selection 
# strategy for these plots. 
k_values = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
results_sse = []
for K in k_values:
    # Bisect with each K value
    labels_sse, total_sse, clusters_sse = bisecting_kmeans_sse(X_clean, K, random_state=42)
    
    # Reassign outliner removed
    fin_labels_sse = reassign_outliers(X_tsne, X_outliers, outlier_indices, clean_indices, labels_sse, clusters_sse)
    
    # Report all three internal measures (SSE, Silhouette Coefficient, Davies-Bouldin Index)
    silhouetteCoe = compute_silhouette(X_tsne, fin_labels_sse)
    DBI = compute_davies_bouldin(X_tsne, fin_labels_sse)

    results_sse.append({
        'K'               : K,
        'SSE'             : total_sse,
        'Silhouette'      : silhouetteCoe,
        'Davies-Bouldin'  : DBI
    })
    print(f"  SSE={total_sse:.1f}, Silhouette={silhouetteCoe:.4f}, DB={DBI:.4f}") # each k report

# Report the same numeric results in a table. Each row is a value of K, and each
# column is one of the three internal measures.
df_results_sse = pd.DataFrame(results_sse)
print(df_results_sse)

# 1. SSE plot
plt.figure()
plt.plot(df_results_sse['K'], df_results_sse['SSE'], marker='o')
plt.xlabel('K')
plt.ylabel('SSE')
plt.title('SSE vs K (Bisecting K-Means)')
plt.grid(True)
plt.show()

# 2. Silhouette plot
plt.figure()
plt.plot(df_results_sse['K'], df_results_sse['Silhouette'], marker='o')
plt.xlabel('K')
plt.ylabel('Silhouette Coefficient')
plt.title('Silhouette vs K (Bisecting K-Means)')
plt.grid(True)
plt.show()

# 3. Davies-Bouldin plot
plt.figure()
plt.plot(df_results_sse['K'], df_results_sse['Davies-Bouldin'], marker='o')
plt.xlabel('K')
plt.ylabel('Davies-Bouldin Index')
plt.title('Davies-Bouldin vs K (Bisecting K-Means)')
plt.grid(True)
plt.show()

# ### 2. Largest approach


# Actually get largest of a cluster
def compute_largest(points):
    km = KMeans(n_clusters=1, n_init=1)
    km.fit(points)
    return km.inertia_
    
# Bisect the thing 
def bisecting_kmeans_largest(X, K, random_state=42):
    # Everything is in 1 big cluster before anything happened
    clusters = [{
        'points'  : X,                    # data
        'indices' : np.arange(len(X)),    # index at each point of data
        'sse'     : compute_largest(X)
    }]

    # Loop until we have K clusters (which is 10 for this assignment)
    while len(clusters) < K:
        # Pick cluster to split (only 1 at the start) using see method
        idx = np.argmax([len(c['points']) for c in clusters])  # largest is here length of it: len(c['points'])
        chosen = clusters.pop(idx)  # chose this cluster to do K mean centroid on 

        # Split choosen cluster
        km = KMeans(n_clusters=2, random_state=random_state, n_init=10)
        km.fit(chosen['points'])
        labels = km.labels_ # Assigned centroid

        # Empty cluster check
        # if all points went to one cluster, force a split
        if len(np.unique(labels)) < 2:
            # find point furthest from centroid
            centroid = np.mean(chosen['points'], axis=0)
            diffs    = chosen['points'] - centroid
            dists    = np.sqrt(np.sum(diffs**2, axis=1))
            furthest = np.argmax(dists)
            # force that point into cluster 1
            labels[furthest] = 1
            
        # Make 2 new cluster from the split
        for label in [0, 1]:
            mask = (labels == label)
            pts  = chosen['points'][mask]
            idxs = chosen['indices'][mask]
            clusters.append({
                'points'  : pts,
                'indices' : idxs,
                'sse'     : compute_sse(pts)  # SSE of new cluster
            })

    # Build the final label array
    final_labels = np.zeros(len(X), dtype=int)
    for cluster_id, c in enumerate(clusters):
        final_labels[c['indices']] = cluster_id + 1  # 1-indexed

    total_sse = sum(c['sse'] for c in clusters)

    return final_labels, total_sse, clusters

# ### Compare two cluster selection strategies (largest SSE vs. largest size) at K = 10


# K=10 SSE results above in part 1
k10_row = df_results_sse[df_results_sse['K'] == 10].iloc[0]

# run largest size at K=10
final_labels_clean_size, total_sse_size, clusters_size = bisecting_kmeans_largest(X_clean, K=10, random_state=42)
all_labels_size = reassign_outliers(X_tsne, X_outliers, outlier_indices,clean_indices, final_labels_clean_size, clusters_size)

sil_size = compute_silhouette(X_tsne, all_labels_size)
db_size  = compute_davies_bouldin(X_tsne, all_labels_size)

# comparison table
df_comparison = pd.DataFrame([
    {
        'Strategy'      : 'Largest SSE',
        'SSE'           : k10_row['SSE'],
        'Silhouette'    : k10_row['Silhouette'],
        'Davies-Bouldin': k10_row['Davies-Bouldin']
    },
    {
        'Strategy'      : 'Largest Size',
        'SSE'           : total_sse_size,
        'Silhouette'    : sil_size,
        'Davies-Bouldin': db_size
    }
])

print("\nTable 2: Strategy Comparison at K=10")
print(df_comparison.to_string(index=False))

strategies = df_comparison['Strategy']

# 1. SSE
plt.figure()
plt.bar(strategies, df_comparison['SSE'])
plt.xlabel('Strategy')
plt.ylabel('SSE')
plt.title('SSE Comparison (K=10)')
plt.grid(True, axis='y')
plt.show()

# 2. Silhouette
plt.figure()
plt.bar(strategies, df_comparison['Silhouette'])
plt.xlabel('Strategy')
plt.ylabel('Silhouette Coefficient')
plt.title('Silhouette Comparison (K=10)')
plt.grid(True, axis='y')
plt.show()

# 3. Davies-Bouldin
plt.figure()
plt.bar(strategies, df_comparison['Davies-Bouldin'])
plt.xlabel('Strategy')
plt.ylabel('Davies-Bouldin Index')
plt.title('Davies-Bouldin Comparison (K=10)')
plt.grid(True, axis='y')
plt.show()

# ### Standard K-Means with K = 10 compare its performance with your best Bisecting K-Means 


km_regular = KMeans(n_clusters=10, random_state=42, n_init=10)
labels_regular = km_regular.fit_predict(X_tsne) + 1

# compute metrics
sil_regular = compute_silhouette(X_tsne, labels_regular)
db_regular  = compute_davies_bouldin(X_tsne, labels_regular)
sse_regular = km_regular.inertia_

print(f"Regular KMeans: SSE={sse_regular:.1f}, "
      f"Silhouette={sil_regular:.4f}, "
      f"DB={db_regular:.4f}")

# Comparison
df_vs_regular = pd.DataFrame([
    {
        'Algorithm'     : 'Bisecting KMeans (Largest SSE)',
        'SSE'           : k10_row['SSE'],
        'Silhouette'    : k10_row['Silhouette'],
        'Davies-Bouldin': k10_row['Davies-Bouldin']
    },
    {
        'Algorithm'     : 'Regular KMeans',
        'SSE'           : sse_regular,
        'Silhouette'    : sil_regular,
        'Davies-Bouldin': db_regular
    }
])

print("\nTable 3: Best Bisecting KMeans vs Regular KMeans at K=10")
print(df_vs_regular.to_string(index=False))

algorithms = df_vs_regular['Algorithm']

# 1. SSE
plt.figure()
plt.bar(algorithms, df_vs_regular['SSE'])
plt.xlabel('Algorithm')
plt.ylabel('SSE')
plt.title('SSE Comparison (K=10)')
plt.xticks(rotation=15)
plt.grid(True, axis='y')
plt.show()

# 2. Silhouette
plt.figure()
plt.bar(algorithms, df_vs_regular['Silhouette'])
plt.xlabel('Algorithm')
plt.ylabel('Silhouette Coefficient')
plt.title('Silhouette Comparison (K=10)')
plt.xticks(rotation=15)
plt.grid(True, axis='y')
plt.show()

# 3. Davies-Bouldin
plt.figure()
plt.bar(algorithms, df_vs_regular['Davies-Bouldin'])
plt.xlabel('Algorithm')
plt.ylabel('Davies-Bouldin Index')
plt.title('Davies-Bouldin Comparison (K=10)')
plt.xticks(rotation=15)
plt.grid(True, axis='y')
plt.show()

# ### Submit


# Preprocessing
data = pd.read_csv('data.txt', header=None)
X = data.values

# Normalize (important for PCA)
X_scaled = X / 255.0

# PCA: reduce 784 → 40 dimensions
pca = PCA(n_components=40, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# t-SNE for clustering space
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
X_tsne = tsne.fit_transform(X_pca)

# Run bisecting KMeans with K=10 (no outlier removal)
labels_sse2, total_sse2, clusters_sse2 = bisecting_kmeans_sse(
    X_tsne, 10, random_state=42
)

# Save submission
submission = pd.DataFrame(labels_sse2)
submission.to_csv('submission.csv', index=False, header=False)

print("SDone")



# Test without outlier removal
# use X_tsne directly (all 10740 points)
labels_no_outlier, total_sse_no_outlier, clusters_no_outlier = bisecting_kmeans_sse(
    X_tsne, 10, random_state=42  # ← X_tsne not X_clean
)

# no need to reassign outliers since we used all points
sil_no_outlier = compute_silhouette(X_tsne, labels_no_outlier)
db_no_outlier  = compute_davies_bouldin(X_tsne, labels_no_outlier)

print("Comparison:")
print(f"With outlier removal:    Silhouette={k10_row['Silhouette']:.4f}, DB={k10_row['Davies-Bouldin']:.4f}")
print(f"Without outlier removal: Silhouette={sil_no_outlier:.4f}, DB={db_no_outlier:.4f}")

# Silhouette Coefficient — for each point, compute the mean intra-cluster 
# distance (a) and the mean nearest-cluster distance (b), then s = (b − a) / max(a, 
# b). Report the average across all points. 

# (measuring how similar a data point is to its own cluster (cohesion) compared to other clusters (separation))

def compute_silhouette(X, labels):
    n = len(X)
    unique_clusters = np.unique(labels) # get all cluster
    silhouette_scores = np.zeros(n) # init to all 0

    for i in range(n):
        point = X[i]
        this_cluster = labels[i]
        # Calc a
        # a is the mean intra-cluster distance (average distance from point i to ALL other points in the same cluster)
        same_mask = (labels == this_cluster) # Make an array, True if same cluster, False if not
        same_mask[i] = False # It self is not consider True
        same_points = X[same_mask] # the array of same points except with self, only keep the one that has the same mask as an array

        # edge case: point is alone
        if len(same_points) == 0:
            silhouette_scores[i] = 0
            continue

        # Euclidean distance from point i to every same-cluster point
        diffs = same_points - point
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        a = np.mean(dists)

        # Calc b
        # b is the mean nearest-cluster distance (for each cluster that is not the cluster of itself)
        other_cluster_means = []
        for cluster in unique_clusters:
            if cluster == this_cluster:
                continue
            other_points = X[labels == cluster]

            # Euclidean distance from point i to every not-same-cluster point
            diffs = other_points - point
            dists = np.sqrt(np.sum(diffs**2, axis=1))
            mean_dist = np.mean(dists)

            # Calc average distance from point i in that cluster then take the minimum of those averages
            other_cluster_means.append(mean_dist)
        
        b = np.min(other_cluster_means)  # select nearest other cluster

        # Calc s: 
        silhouette_scores[i] = (b - a) / max(a, b)

    # return average across all points
    return np.mean(silhouette_scores)

# Davies-Bouldin Index — for each cluster, compute the ratio of within-cluster 
# scatter to between-cluster separation against every other cluster, then take the 
# average of the worst-case ratio per cluster. Lower values indicate better 
# clustering.  

# (Are my clusters compact AND well separated from each other?)

# For each cluster: how spread out am I internally? (scatter), how far away is the other cluster? (separation), what is the worst case ratio?
# Scatter (within-cluster): average distance from each point to its centroid
# Separation (between-cluster): distance between centroid A and centroid B

# Steps: 
# Find centroid of each cluster
# Find scatter of each cluster
# For each cluster find its WORST neighbor (with ratio)
# Average all worst cases

def compute_davies_bouldin(X, labels):
    unique_clusters = np.unique(labels)
    centroids = {} # each cluster has 1
    scatter   = {} # the worst ratio scatter of each cluster

    for c in unique_clusters:
        points = X[labels == c] # all points of its own cluster to find centroid

        # centroid is average of all points
        centroid = np.mean(points, axis=0)
        centroids[c] = centroid

        # scatter is average distance from each point to centroid
        diffs = points - centroid
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        scatter[c] = np.mean(dists)

    worst_ratios = []
    for i in unique_clusters:
        ratios_i = []
        
        for j in unique_clusters:
            if i == j:
                continue # don't compare to itself

            # separation is distance between two centroids
            diff = centroids[i] - centroids[j]
            separation = np.sqrt(np.sum(diff**2))

            # ratio calc then append to later get only the worst one
            ratio = (scatter[i] + scatter[j]) / separation
            ratios_i.append(ratio)
            
        # worst case for cluster i is highest ratio
        worst_ratios.append(np.max(ratios_i))

    return np.mean(worst_ratios) # average of the worst-case ratio per cluster

# Outlier reassignment because we remove outliner in the pro processing:
# Outlier Reassignment
def reassign_outliers(X_pca, X_outliers, outlier_indices, clean_indices, final_labels_clean, clusters):
    # full label array for all 10740 points
    all_labels = np.zeros(len(X_pca), dtype=int)
    
    # fill in clean point labels using their original indices
    all_labels[clean_indices] = final_labels_clean
    # outlier positions are still 0 at this point
    
    # compute centroid of each final cluster
    centroids = []
    for c in clusters:
        centroid = np.mean(c['points'], axis=0)
        centroids.append(centroid)
    centroids = np.array(centroids)
    
    # Assign each outlier to the nearest centroid
    for i, outlier_idx in enumerate(outlier_indices):
        point = X_outliers[i]              
        
        # distance from this outlier to every cluster centroid
        diffs = centroids - point                  
        dists = np.sqrt(np.sum(diffs**2, axis=1))   
        
        # nearest centroid index
        nearest_cluster = np.argmin(dists) + 1
        all_labels[outlier_idx] = nearest_cluster
    
    return all_labels 

# ### Iris testing


# from sklearn.datasets import load_iris
# from sklearn.preprocessing import StandardScaler
# import numpy as np

# iris = load_iris()
# X_iris = iris.data        # (150, 4) - 4 features
# y_iris = iris.target      # true labels (0,1,2) for verification

# # use StandardScaler here because iris has mixed features
# # (not pixels, so /255 doesn't apply)
# scaler = StandardScaler()
# X_iris_scaled = scaler.fit_transform(X_iris)

# print(f"Iris dataset shape: {X_iris_scaled.shape}")
# print(f"True clusters: {np.unique(y_iris)}")
# print(f"Points per true cluster: {np.bincount(y_iris)}")

#:))))|