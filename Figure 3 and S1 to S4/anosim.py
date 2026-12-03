import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

def standalone_anosim(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series, 
    permutations: int = 999, 
    seed: int | None = None
) -> tuple[float, float]:
    """
    Computes ANOSIM R statistic and Monte Carlo p-value directly from a DataFrame.
    
    Distance metric: 1 - |rho| (Spearman correlation distance)
    """
    # 1. Compute 1 - |rho| distance matrix
    rho, _ = spearmanr(df, axis=0)
    dist_matrix = 1.0 - np.abs(rho)
    
    n_samples = dist_matrix.shape[0]
    if n_samples != len(grouping):
        raise ValueError("Grouping length must match number of DataFrame columns.")
        
    # 2. Extract upper triangle indices and rank the condensed distances
    tri_idxs = np.triu_indices(n_samples, k=1)
    condensed_dists = dist_matrix[tri_idxs]
    ranked_dists = rankdata(condensed_dists, method="average")
    
    # 3. Convert categorical grouping labels into numeric array
    _, numeric_grouping = np.unique(grouping, return_inverse=True)
    
    # 4. Pre-calculate divisor
    divisor = n_samples * ((n_samples - 1) / 4.0)
    
    def compute_r(grp: np.ndarray) -> float:
        # Boolean mask where True means pairs belong to the same group
        same_group_matrix = np.equal.outer(grp, grp)
        same_group_tri = same_group_matrix[tri_idxs]
        
        r_W = np.mean(ranked_dists[same_group_tri])       # Within group mean rank
        r_B = np.mean(ranked_dists[~same_group_tri])      # Between group mean rank
        
        return (r_B - r_W) / divisor

    # 5. Observed statistic
    obs_stat = compute_r(numeric_grouping)
    
    # 6. Monte Carlo Permutations
    if permutations > 0:
        rng = np.random.default_rng(seed)
        perm_stats = np.empty(permutations, dtype=np.float64)
        
        for i in range(permutations):
            perm_grouping = rng.permutation(numeric_grouping)
            perm_stats[i] = compute_r(perm_grouping)
            
        p_value = (np.sum(perm_stats >= obs_stat) + 1.0) / (permutations + 1.0)
    else:
        p_value = np.nan

    return float(obs_stat), float(p_value)

def mantel(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series, 
    permutations: int = 999, 
    seed: int | None = None
) -> tuple[float, float]:
    """
    Computes Mantel test statistic and Monte Carlo p-value comparing a 1 - |rho|
    correlation distance matrix against a categorical grouping model distance matrix.
    """
    # 1. Compute 1 - |rho| distance matrix
    rho, _ = spearmanr(df, axis=0)
    # Fisher Z-transform to stabilize variance
    z_rho = np.arctanh(np.clip(rho, -0.9999, 0.9999))
    
    n_samples = z_rho.shape[0]

    if n_samples != len(grouping):
        raise ValueError("Length of grouping must match the number of columns in df.")

    # 2. Construct binary model distance matrix (0 if same group, 1 if different)
    _, numeric_grouping = np.unique(grouping, return_inverse=True)
    model_matrix = (numeric_grouping[:, None] != numeric_grouping[None, :]).astype(float)
    model_matrix = (~model_matrix.astype(bool)).astype(float)
    
    # 3. Extract upper triangles
    tri_idxs = np.triu_indices(n_samples, k=1)
    x = z_rho[tri_idxs]

    # Calculate mantel r statistic
    def calc_mantel_r(model_matrix: np.ndarray) -> float:
        # Extract upper triangle of the model matrix
        y = model_matrix[tri_idxs]
        r, _ = spearmanr(x, y)
        return r
    
    # 4. Observed statistic
    mantel_stat = calc_mantel_r(model_matrix)

    # 5. Monte Carlo Permutations (Permuting object labels, not condensed vectors)
    if permutations > 0:
        rng = np.random.default_rng(seed)
        perm_stats = np.empty(permutations, dtype=np.float64)

        for i in range(permutations):
            perm_idx = rng.permutation(n_samples)
            # Permute rows and columns of the model distance matrix
            perm_model_matrix = model_matrix[perm_idx][:, perm_idx]
            perm_stats[i] = calc_mantel_r(perm_model_matrix)

        p_value = (np.sum(perm_stats >= mantel_stat) + 1.0) / (permutations + 1.0)
    else:
        p_value = np.nan

    return mantel_stat, float(p_value)

def permanova(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series, 
    permutations: int = 999, 
    seed: int | None = None
) -> tuple[float, float, float]:
    """
    Computes PERMANOVA F-statistic, pseudo-R2, and Monte Carlo p-value.
    
    Returns:
        (f_stat, r2, p_value)
    """
    rho, _ = spearmanr(df, axis=0)
    dist_matrix = 1.0 - np.abs(rho)
    n_samples = dist_matrix.shape[0]

    if n_samples != len(grouping):
        raise ValueError("Length of grouping must match number of columns in df.")

    _, numeric_grouping = np.unique(grouping, return_inverse=True)
    
    # Gower's centered matrix: A = -0.5 * D^2, G = H A H
    A = -0.5 * (dist_matrix ** 2)
    H = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
    G = H @ A @ H

    # One-hot encoding matrix for groups (n_samples x n_groups)
    groups = np.unique(numeric_grouping)
    n_groups = len(groups)
    
    def compute_stats(grp: np.ndarray) -> tuple[float, float]:
        # Construct design matrix X
        X = np.zeros((n_samples, n_groups))
        for i, g in enumerate(groups):
            X[grp == g, i] = 1.0
            
        # Hat matrix projection to calculate SS_between
        # Since X columns are orthogonal: (X^T X)^{-1} X^T G X
        group_sizes = X.sum(axis=0)
        ss_total = np.trace(G)
        
        # Matrix multiplication for group projections
        ss_between = np.sum([
            (X[:, g_idx] @ G @ X[:, g_idx]) / group_sizes[g_idx] 
            for g_idx in range(n_groups)
        ])
        ss_within = ss_total - ss_between
        
        df_between = n_groups - 1
        df_within = n_samples - n_groups
        
        f_stat = (ss_between / df_between) / (ss_within / df_within)
        r2 = ss_between / ss_total
        return float(f_stat), float(r2)

    obs_f, obs_r2 = compute_stats(numeric_grouping)

    if permutations > 0:
        rng = np.random.default_rng(seed)
        perm_f = np.empty(permutations, dtype=np.float64)

        for i in range(permutations):
            perm_grouping = rng.permutation(numeric_grouping)
            perm_f[i], _ = compute_stats(perm_grouping)

        p_value = (np.sum(perm_f >= obs_f) + 1.0) / (permutations + 1.0)
    else:
        p_value = np.nan

    return obs_f, obs_r2, float(p_value)

def silhouette_analysis(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series
) -> tuple[float, pd.Series]:
    """
    Computes global mean silhouette score and per-column silhouette scores.
    
    Returns:
        (mean_silhouette_score, per_tract_scores)
    """
    rho, _ = spearmanr(df, axis=0)
    dist_matrix = 1.0 - np.abs(rho)
    n_samples = dist_matrix.shape[0]

    if n_samples != len(grouping):
        raise ValueError("Length of grouping must match number of columns in df.")

    labels = np.array(grouping)
    unique_labels = np.unique(labels)
    
    if len(unique_labels) < 2:
        raise ValueError("Silhouette analysis requires at least 2 distinct groups.")

    s_i = np.zeros(n_samples)

    for i in range(n_samples):
        own_label = labels[i]
        own_mask = (labels == own_label)
        own_mask[i] = False  # Exclude self
        
        # Mean intra-cluster distance a(i)
        if np.sum(own_mask) == 0:
            a_i = 0.0
        else:
            a_i = np.mean(dist_matrix[i, own_mask])

        # Mean nearest-cluster distance b(i)
        b_i = np.inf
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_mask = (labels == other_label)
            mean_dist_other = np.mean(dist_matrix[i, other_mask])
            if mean_dist_other < b_i:
                b_i = mean_dist_other

        # Silhouette score for sample i
        max_ab = max(a_i, b_i)
        s_i[i] = (b_i - a_i) / max_ab if max_ab > 0 else 0.0

    mean_s = float(np.mean(s_i))
    tract_scores = pd.Series(s_i, index=df.columns, name="silhouette_score")
    
    return mean_s, tract_scores

def newman_modularity(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series
) -> float:
    """
    Computes Newman's Modularity (Q) on the weighted affinity matrix (|rho|).
    Citation: Newman, M. E. (2006). PNAS.
    """
    rho, _ = spearmanr(df, axis=0)
    A = np.abs(rho)
    np.fill_diagonal(A, 0.0)  # Zero out self-loops
    
    m = np.sum(A) / 2.0
    if m == 0:
        return 0.0

    k = np.sum(A, axis=1)  # Node degrees / total weight per tract
    _, numeric_grouping = np.unique(grouping, return_inverse=True)

    # Kronecker delta: 1 if tracts belong to the same anatomical group, 0 otherwise
    same_group = (numeric_grouping[:, None] == numeric_grouping[None, :])

    # Newman's Null Model Matrix
    P = np.outer(k, k) / (2.0 * m)
    
    # Q = (1 / 2m) * sum((A_ij - P_ij) * delta(c_i, c_j))
    Q = np.sum((A - P) * same_group) / (2.0 * m)
    return float(Q)

from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score

def spectral_clustering_ari(
    df: pd.DataFrame, 
    grouping: list[str] | pd.Series,
    seed: int | None = None
) -> float:
    """
    Applies Spectral Clustering on |rho| and computes the Adjusted Rand Index (ARI)
    against anatomical labels.
    Citations: Ng et al. (2001) NeurIPS; Hubert & Arabie (1985) J. Classification.
    """
    rho, _ = spearmanr(df, axis=0)
    affinity = np.abs(rho)
    
    n_clusters = len(np.unique(grouping))
    
    sc = SpectralClustering(
        n_clusters=n_clusters, 
        affinity='precomputed', 
        random_state=seed
    )
    predicted_labels = sc.fit_predict(affinity)
    
    return float(adjusted_rand_score(grouping, predicted_labels))

WEEKS = [33, 36, 39]
METRICS = ["FA", "MD", "RD", "AD"] 
LABELS = ['SLF', 'EC', 'IFO', 'UNC', 'CC', 'TAP']
cols = ['Template'] + [f"{m}_{t}_{s}" for m in METRICS for t in LABELS for s in ['L', 'R']]

PATH = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(PATH)
# Ensure this points to your actual file location
os.chdir(PATH) 
sheet0 = pd.read_excel((PARENT + "\\Asymmetry All DataFrame.xlsx"))
sheet0 = sheet0[~(sheet0["BabyID"].str.contains("_", na=False))]

COLOR_MAP_METRICS = {'FA': 'tab:orange', 'MD': 'tab:blue', 'RD': 'tab:purple', 'AD': 'tab:green'}
METRIC_COLORS = COLOR_MAP_METRICS
TRACT_NORM = {'SLF': 1, 'EC': 2, 'UNC': 2, 'IFO': 2, 'CC': 3, 'TAP': 3}

# UPDATED RGB COLORS (Normalized 0-1)
ANAT_COLORS = {
    1: (0.000, 0.500, 0.500),  # Dorsal (Dark Teal)
    2: (0.650, 0.000, 0.200),  # Ventral (Crimson / Burgundy)
    3: (0.750, 0.450, 0.000)   # Commissural (Dark Gold / Ochre)
}
ANAT_NAMES = {1: 'Dorsal', 2: 'Ventral', 3: 'Commissural'}
print(sheet0)


for metric in METRICS:
    for week in WEEKS:
        data_week = sheet0[sheet0['Template'] == week]
    
        l_labs = [f"{metric}_{t}_L" for t in LABELS]
        r_labs = [f"{metric}_{t}_R" for t in LABELS]
        labs = [val for pair in zip(l_labs, r_labs) for val in pair]
        subset = data_week[labs]

        membership = subset.columns.str.split('_').str[1].tolist()
        membership = [ANAT_NAMES[TRACT_NORM[tract]] for tract in membership]

        mantel_stat, mantel_p = mantel(subset, membership, permutations=999, seed=42)
        print(f"Week {week}, Metric {metric}: Mantel r = {mantel_stat:.4f}, p = {mantel_p:.4f}")

