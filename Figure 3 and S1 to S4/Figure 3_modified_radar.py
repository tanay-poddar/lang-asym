from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform as sq
from sklearn.metrics import adjusted_rand_score
from sklearn.utils import shuffle
import os
import warnings
from scipy import stats
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm, trange
import seaborn as sns
import pickle
from pvclust import PvClust

warnings.filterwarnings("ignore")

# =========================================
# === 1. CONFIGURATION ====================
# =========================================
SEED = 42
np.random.seed(SEED)

# os change directory to current file location

# Set Global Font to Arial
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['savefig.transparent'] = True
plt.rcParams['savefig.dpi'] = 600

# --- STATISTICAL PARAMETERS ---
N_BOOT = 10000
N_PERM = 10000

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

# =========================================
# === 2. HELPER FUNCTIONS =================
# =========================================
def shapiro():
    output_df = pd.DataFrame(columns=['Metric', 'Template', 'Tract', 'W_statistic', 'p_value'])
    for METRIC in METRICS:
        for template in sheet0["Template"].unique():
            for tract in LABELS:
                left = sheet0[sheet0["Template"] == template][METRIC + "_" + tract + "_L"]
                right = sheet0[sheet0["Template"] == template][METRIC + "_" + tract + "_R"]
                w_statistic_left, p_value_left = stats.shapiro(left)
                w_statistic_right, p_value_right = stats.shapiro(right)
                output_df.loc[len(output_df)] = [METRIC, template, tract, w_statistic_left, p_value_left]
                output_df.loc[len(output_df)] = [METRIC, template, tract, w_statistic_right, p_value_right]
    return output_df

def star_significance(p):
        if p < 0.001:
            return '***'
        elif p < 0.01:
            return '**'
        elif p < 0.05:
            return '*'
        else:
            return 'ns'
        
def idenhomo(override=False):
    if not override and os.path.exists("identity_homogeneity_results.csv"):
        return pd.read_csv("identity_homogeneity_results.csv")
    
    output_df = pd.DataFrame(columns=['Metric', 'Template', 'Homo_Identity', 'Statistic', 'p_value'])
    def test_statistic_identity(n, S, sigma):
        p = len(S)
        det_sigma = np.linalg.det(sigma)
        det_S = np.linalg.det(S)
        if det_S <= 0 or det_sigma <= 0:
            return 0.0
        return (n - 1) * (
            np.log(det_sigma) - np.log(det_S) + np.trace(S @ np.linalg.inv(sigma)) - p
        )
    
    def test_statistic_homo(n, S):
        p = len(S)
        if p <= 1:
            return 0
        s = 1 ** 0.5
        off_diag_sum = np.sum(S) - np.trace(S)
        r = off_diag_sum /(p*(p-1))
        det_S = np.linalg.det(S)
        if det_S <= 0 or (1 - r) <= 0 or (1 + (p - 1) * r) <= 0:
            return 0.0
        u_h = det_S/(((s**2)**p) * ((1-r)**(p-1)) * (1+(p-1)*r))
        u_prime = -((n-1)-(p*((p+1)**2)*(2*p-3))/(6 *(p-1)*(p**2 + p - 4)))*np.log(u_h)
        return u_prime

    for metric in METRICS:
        for template in sheet0["Template"].unique():
            template_df = sheet0[sheet0["Template"] == template]
            metric_df = template_df[[f"{metric}_{tract}_{side}" for tract in LABELS for side in ['L', 'R']]]
            corr, _ = stats.spearmanr(metric_df)

            n = len(template_df)
            p = len(corr)
            identity = np.identity(len(corr))

            stat_id = test_statistic_identity(n, corr, identity)
            df_id = int(0.5 * p * (p + 1))
            p_val_id = stats.chi2.sf(stat_id, df_id) if df_id > 0 else 1.0

            stat_homo = test_statistic_homo(n, corr)
            df_homo = int(0.5 * p * (p + 1) - 2)
            p_val_homo = stats.chi2.sf(stat_homo, df_homo) if df_homo > 0 else 1.0

            output_df.loc[len(output_df)] = [metric, template, 'Homogeneous', stat_homo, p_val_homo]
            output_df.loc[len(output_df)] = [metric, template, 'Identity', stat_id, p_val_id]

    # Adjust pvalue within 'Homogeneous'/'Identity' and by metric with multiple corrections
    output_df['p_adj'] = multipletests(output_df['p_value'], method='fdr_bh')[1]
    output_df['Significance'] = output_df['p_adj'].apply(star_significance)

    output_df.to_csv("identity_homogeneity_results.csv", index=False)
    return output_df

def get_correlation_distributions(override=False):
    if not override and os.path.exists("correlation_distributions.csv"):
        return pd.read_csv("correlation_distributions.csv")

    results = []
    templates = sorted(sheet0["Template"].unique()) # Assuming [33, 36, 39]
    
    for metric in METRICS:
        # Generate the specific column headers for this metric
        labels = [f"{metric}_{t}_{s}" for t in LABELS for s in ["L", "R"]]
        iu = np.triu_indices(len(labels), k=1)
        
        for t in templates:
            sub = sheet0[sheet0["Template"] == t][labels].values
            
            # Extract pairwise correlations for the whole network
            R_matrix = stats.spearmanr(sub).correlation
            edges = R_matrix[iu]
            
            df_dist = pd.DataFrame({
                "Metric": metric,
                "Template": t,
                "Group": f"{metric} (Week {t})", # Unified column for the y-axis rows
                "Spearman_R": edges
            })
            results.append(df_dist)
    
    results_df = pd.concat(results, ignore_index=True)
    results_df.to_csv("correlation_distributions.csv", index=False)
    return results_df

def extract_eigenmetrics(R):
    # Return PC1 share and entropy of eigenvalues
    eigvals = np.linalg.eigvalsh(R)
    eigvals = np.sort(eigvals)[::-1]
    eigvals = np.clip(eigvals, 1e-10, None)
    total_var = np.sum(eigvals)
    return eigvals[0] / total_var, -np.sum((eigvals / total_var) * np.log(eigvals / total_var))

def extract_strength(R):
    iu = np.triu_indices_from(R, k=1)
    return np.nanmedian(R[iu])

def analyze_group_metrics(n_boot=N_BOOT, n_perm=N_PERM, seed=SEED, override=False):
    outfile = f"metrics_bootstrap_permutation_{n_boot}boot_{n_perm}perm.csv"
    if not override and os.path.exists(outfile):
        return pd.read_csv(outfile)

    rng = np.random.default_rng(seed)
    results = []
    templates = sorted(sheet0["Template"].unique())


    for metric in METRICS:
        labels = [f"{metric}_{t}_{s}" for t in LABELS for s in ["L", "R"]]
        iu = np.triu_indices(len(labels), k=1)

        for t in templates:
            sub = sheet0[sheet0["Template"] == t][labels].values
            n, m = sub.shape
            
            R_obs = stats.spearmanr(sub).correlation
            med_strength_obs = extract_strength(R_obs)
            pc1_obs, entropy_obs = extract_eigenmetrics(R_obs)

            indices = np.arange(n)

            def boot_metric(idx, func):
                x = sub[idx.astype(int)]
                R = stats.spearmanr(x, axis=0).correlation
                if R is None or R.ndim != 2:
                    raise ValueError("Invalid correlation matrix computed")
                return func(R)

            ci_med = stats.bootstrap((indices,), statistic=lambda x: boot_metric(x, extract_strength), axis=0, vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval
            ci_pc1 = stats.bootstrap((indices,), statistic=lambda x: boot_metric(x, lambda R: extract_eigenmetrics(R)[0]), axis=0, vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval
            ci_entropy = stats.bootstrap((indices,), statistic=lambda x: boot_metric(x, lambda R: extract_eigenmetrics(R)[1]), axis=0, vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval

            ci_med = [ci_med.low, ci_med.high]
            ci_pc1 = [ci_pc1.low, ci_pc1.high]
            ci_entropy = [ci_entropy.low, ci_entropy.high]

            # Unified Permutation Loop (Fast independent column shuffle)
            perm_strength, perm_pc1, perm_entropy = np.zeros(n_perm), np.zeros(n_perm), np.zeros(n_perm)
            for p in trange(n_perm, desc=f"Perm {metric} - {t}", leave=False):
                idx_perm = np.random.rand(n, m).argsort(axis=0)
                permuted_sub = np.take_along_axis(sub, idx_perm, axis=0)
                R_perm = stats.spearmanr(permuted_sub).correlation
                perm_strength[p] = extract_strength(R_perm)
                perm_pc1[p], perm_entropy[p] = extract_eigenmetrics(R_perm)

            results.append({
                "Metric": metric, "Template": t,
                "Median_Strength": med_strength_obs,
                "Median_Strength_CI": ci_med,
                "PC1": pc1_obs,
                "PC1_CI": ci_pc1,
                "Entropy": entropy_obs,
                "Entropy_CI": ci_entropy,
                "P_Med": max(np.mean(perm_strength >= med_strength_obs), 1/n_perm),
                "P_Pc1": max(np.mean(perm_pc1 >= pc1_obs), 1/n_perm),
                "P_Entropy": max(np.mean(perm_entropy <= entropy_obs), 1/n_perm)
            })

    df = pd.DataFrame(results)
    for p_col in ["P_Med", "P_Pc1", "P_Entropy"]:
        df[f"{p_col}_Adj"] = multipletests(df[p_col], method="fdr_bh")[1]
        df[f"Significance_{p_col.split('_')[1]}"] = df[f"{p_col}_Adj"].apply(star_significance)
        
    df.to_csv(outfile, index=False)
    return df

def analyze_group_comparisons(n_boot=N_BOOT, n_perm=N_PERM, seed=SEED, override=False):
    outfile = f"group_pairwise_comparisons_{n_boot}_{n_perm}.csv"
    if not override and os.path.exists(outfile):
        return pd.read_csv(outfile)
    
    def compute_difference(R1, R2, func):
        return func(R1) - func(R2)
    
    rng = np.random.default_rng(seed)
    results = []
    templates = sorted(sheet0["Template"].unique())
    group_data = {t: sheet0[sheet0["Template"] == t].copy() for t in templates}

    for metric in METRICS:
        labels = [f"{metric}_{t}_{s}" for t in LABELS for s in ["L", "R"]]
        
        # Pre-extract matrices and indices
        R_obs = {t: stats.spearmanr(group_data[t][labels].values).correlation for t in templates}
        iu = np.triu_indices_from(R_obs[templates[0]], k=1)

        for i in range(len(templates)):
            for j in range(i + 1, len(templates)):
                t1, t2 = templates[i], templates[j]
                sub1, sub2 = group_data[t1][labels].values, group_data[t2][labels].values
                n1, n2 = sub1.shape[0], sub2.shape[0]
                combined = np.vstack([sub1, sub2])

                # Observed calculations
                diff_strength_obs = compute_difference(R_obs[t1], R_obs[t2], extract_strength)
                diff_pc1_obs = compute_difference(R_obs[t1], R_obs[t2], lambda R: extract_eigenmetrics(R)[0])
                diff_ent_obs = compute_difference(R_obs[t1], R_obs[t2], lambda R: extract_eigenmetrics(R)[1])

                def boot_diff(idx1, idx2, func):
                    s1 = sub1[idx1.astype(int)]
                    s2 = sub2[idx2.astype(int)]
                    R1 = stats.spearmanr(s1).correlation
                    R2 = stats.spearmanr(s2).correlation
                    return compute_difference(R1, R2, func)

                indices1 = np.arange(n1)
                indices2 = np.arange(n2)

                # Unified Bootstrap Loop
                ci_strength = stats.bootstrap((indices1, indices2), lambda x, y: boot_diff(x, y, extract_strength), vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval
                ci_pc1 = stats.bootstrap((indices1, indices2), lambda x, y: boot_diff(x, y, lambda R: extract_eigenmetrics(R)[0]), vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval
                ci_ent = stats.bootstrap((indices1, indices2), lambda x, y: boot_diff(x, y, lambda R: extract_eigenmetrics(R)[1]), vectorized=False, n_resamples=n_boot, random_state=rng).confidence_interval

                ci_strength = [ci_strength.low, ci_strength.high]
                ci_pc1 = [ci_pc1.low, ci_pc1.high]
                ci_ent = [ci_ent.low, ci_ent.high]

                # Unified Permutation Loop
                p_strength, p_pc1, p_ent = np.zeros(n_perm), np.zeros(n_perm), np.zeros(n_perm)
                for p in tqdm(range(n_perm), desc=f"Perm Comp {metric}: {t1}-{t2}", leave=False):
                    perm = rng.permutation(n1 + n2)
                    R1p = stats.spearmanr(combined[perm[:n1]]).correlation
                    R2p = stats.spearmanr(combined[perm[n1:]]).correlation

                    p_strength[p] = compute_difference(R1p, R2p, extract_strength)
                    p_pc1[p] = compute_difference(R1p, R2p, lambda R: extract_eigenmetrics(R)[0])
                    p_ent[p] = compute_difference(R1p, R2p, lambda R: extract_eigenmetrics(R)[1])

                results.append({
                    "Metric": metric, "Comparison": f"{t1} vs {t2}",
                    "Observed_Strength_Diff": diff_strength_obs,
                    "CI_Strength_Diff": ci_strength,
                    "p_value_Strength_Diff": (np.sum(np.abs(p_strength) >= np.abs(diff_strength_obs)) + 1) / (n_perm + 1),

                    "Observed_Pc1_Diff": diff_pc1_obs,
                    "CI_Pc1_Diff": ci_pc1,
                    "p_value_Pc1_Diff": (np.sum(np.abs(p_pc1) >= np.abs(diff_pc1_obs)) + 1) / (n_perm + 1),
                    
                    "Observed_Entropy_Diff": diff_ent_obs,
                    "CI_Entropy_Diff": ci_ent,
                    "p_value_Entropy_Diff": (np.sum(np.abs(p_ent) >= np.abs(diff_ent_obs)) + 1) / (n_perm + 1)
                })

    df = pd.DataFrame(results)
    p_cols = ["p_value_Strength_Diff", "p_value_Pc1_Diff", "p_value_Entropy_Diff"]
    for p_col in p_cols:
        df[p_col.replace("p_value", "p_adj")] = multipletests(df[p_col], method="fdr_bh")[1]
        df[p_col.replace("p_value", "Significance")] = df[p_col.replace("p_value", "p_adj")].apply(star_significance)

    df.to_csv(outfile, index=False)
    return df

def get_cluster_definitions(Z, n_leaves):
    cluster_sets = {}
    for i, row in enumerate(Z):
        left, right = int(row[0]), int(row[1])
        left_set = {left} if left < n_leaves else cluster_sets[left - n_leaves]
        right_set = {right} if right < n_leaves else cluster_sets[right - n_leaves]
        cluster_sets[i] = left_set.union(right_set)
    return cluster_sets

def get_ground_truth(labels):
    gt = []
    for lbl in labels:
        base = lbl.rsplit('_', 1)[0]
        for m in METRICS: 
            base = base.replace(f"{m}_", "")
        gt.append(TRACT_NORM.get(base, 0))
    return np.array(gt)

def process_clustering_metric_week(subset, metric, week, n_boot=N_BOOT, n_perm=N_PERM, seed=SEED, override=False):
    """
    multiscale bootstrap resampling (PvClust) to compute Approximately Unbiased (AU)

    p-values/support for hierarchical clustering nodes, along with ARI permutation testing.
    """
    # Check if a pickle file exists in the folder "clustering" for this metric and week to avoid recomputation
    if os.path.exists(f"clustering/{metric}_{week}.pkl") and not override:
        with open(f"clustering/{metric}_{week}.pkl", "rb") as f:
            return pickle.load(f)
    
    rng = np.random.default_rng(seed)

    n_samples = subset.shape[0]
    l_labs = [f"{metric}_{t}_L" for t in LABELS]
    r_labs = [f"{metric}_{t}_R" for t in LABELS]
    labs = [val for pair in zip(l_labs, r_labs) for val in pair]
    
    # 1. Compute Empirical (Observed) Matrix
    corr = subset.corr(method='spearman')
    dist_matrix = (1 - corr).fillna(0)  # Use absolute values for distance
    Z_main = hierarchy.linkage(sq(dist_matrix.values), method='average')
    
    n_leaves = len(Z_main) + 1
    main_clusters = get_cluster_definitions(Z_main, n_leaves)
    gt = get_ground_truth([c.replace(f"{metric}_", "") for c in labs])
    pv_data = subset[labs].copy()

    pv = PvClust(method_dist='spearman', method_hclust='average', nboot=n_boot, parallel=True, iseed=seed)
    pv.fit(pv_data.values.T) # Transpose to cluster variables (tracts) instead of samples

    node_supports = {}
    node_au = {}
    se_supports = {}
    se_au = {}

    for i, edge in enumerate(pv.edges_):
        node_supports[i] = 100.0 * edge["p"]["bp"]
        node_au[i] = 100.0 * edge["p"]["au"]
        se_supports[i] = edge["se"]["bp"]
        se_au[i] = edge["se"]["au"]
    
    
    # --- UNIFIED BOOTSTRAP LOOP (Runs exactly N_BOOT times total) ---
    def boot_ari(indices):
        data = subset.iloc[indices]
        if data.var().min() == 0:
            return np.nan
        b_corr = data.corr(method='spearman')
        b_dist = (1 - b_corr).fillna(0)
        Z_boot = hierarchy.linkage(sq(b_dist.values, checks=False), method='average')
        cluster_labels_boot = hierarchy.fcluster(Z_boot, t=3, criterion='maxclust')
        return adjusted_rand_score(gt, cluster_labels_boot)
    
    indices = np.arange(n_samples)
    ari_bootstrap_result = stats.bootstrap((indices,), boot_ari, vectorized=False, n_resamples=n_boot, random_state=rng)

    homology_probs = []
    immediate_pairs = set()
    label_to_idx = {label: i for i, label in enumerate(labs)}
    for row in Z_main:
        node_a, node_b = int(row[0]), int(row[1])
        if node_a < n_leaves and node_b < n_leaves:
            immediate_pairs.add(frozenset((node_a, node_b)))

    for t in LABELS:
        col_l, col_r = f"{metric}_{t}_L", f"{metric}_{t}_R"

        if col_l in label_to_idx and col_r in label_to_idx:
            idx_l, idx_r = label_to_idx[col_l], label_to_idx[col_r]
            homology_probs.append(int(frozenset((idx_l, idx_r)) in immediate_pairs))
        else:
            homology_probs.append(np.nan)

    # --- PERMUTATION LOOP FOR ARI NULL DISTRIBUTION ---
    cluster_labels_main = hierarchy.fcluster(Z_main, t=3, criterion='maxclust')
    observed_ari = adjusted_rand_score(gt, cluster_labels_main)
    null_scores = []
    for _ in trange(n_perm, desc=f"Permutation {metric} at Week {week}", leave=False):
        shuffled_truth = shuffle(gt)
        null_scores.append(adjusted_rand_score(shuffled_truth, cluster_labels_main))
    p_val = (np.sum(np.array(null_scores) >= observed_ari) + 1) / (n_perm + 1)

    # --- AGGREGATE RESULTS ---
    ci_ari = ari_bootstrap_result.confidence_interval
    ci_ari = [ci_ari.low, ci_ari.high]

    ari_metrics = {
        'Observed_ARI': observed_ari,
        'p_value': p_val,
        'Bootstrapped_ARI': np.nanmean(ari_bootstrap_result.bootstrap_distribution),
        'Bootstrapped_ARI_CI': ci_ari,
        'Ground_Truth': gt.tolist(),
        'Predicted': cluster_labels_main.tolist()
    }

    pv_results = {
        'Node_Supports': node_supports,
        'Node_AU': node_au,
        'SE_Supports': se_supports,
        'SE_AU': se_au
    }
    
    # Save results to a pickle file for future reference
    os.makedirs("clustering", exist_ok=True)
    with open(f"clustering/{metric}_{week}.pkl", "wb") as f:
        pickle.dump((Z_main, pv_results, ari_metrics, homology_probs), f)

    return Z_main, pv_results, ari_metrics, homology_probs


# =========================================
# === 3. MAIN PROCESSING ==================
# =========================================

print(f"Processing Data with {N_PERM} perms & {N_BOOT} boots (this will take time)...")

idenhomo()
analyze_group_metrics()
analyze_group_comparisons()

print('Done with group differences')

radar_data = {w: {m: [] for m in METRICS} for w in WEEKS}
rd_linkages = {} 
rd_node_aus = {} 
max_rd_distance = 0 

ari_rows = []
homology_rows = []
node_aus_rows = []

for week in WEEKS:
    data_week = sheet0[sheet0['Template'] == week]
    for metric in METRICS:
        l_labs = [f"{metric}_{t}_L" for t in LABELS]
        r_labs = [f"{metric}_{t}_R" for t in LABELS]
        labs = [val for pair in zip(l_labs, r_labs) for val in pair]
        subset = data_week[labs]
        
        # Run consolidated computation
        Z, pv_results, ari_meta, boot_probs = process_clustering_metric_week(subset, metric, week)

        aus = pv_results['Node_AU']
        supports = pv_results['Node_Supports']
        
        # Store primary loop requirements
        if metric == 'RD':
            rd_linkages[week] = Z
            max_rd_distance = max(max_rd_distance, Z[:, 2].max())
            rd_node_aus[week] = aus

        # Instead of boot_probs, store the correlational distances for tract pairs, like SLF_L and SLF_R, etc. This will be used for radar plotting.
        for t_idx, t in enumerate(LABELS):
            col_l, col_r = f"{metric}_{t}_L", f"{metric}_{t}_R"
            if col_l in subset.columns and col_r in subset.columns:
                radar_data[week][metric].append(subset[col_l].corr(subset[col_r]))
        
        # Collect data for flat disk writing
        for node, au in aus.items():
            node_aus_rows.append({"Metric": metric, "Template": week, "Node": node, "AU": au})
            
        for t_idx, t in enumerate(LABELS):
            if f"{metric}_{t}_L" in subset.columns and f"{metric}_{t}_R" in subset.columns:
                l_idx = subset.columns.get_loc(f"{metric}_{t}_L")
                r_idx = subset.columns.get_loc(f"{metric}_{t}_R")
                homology_rows.append({"Metric": metric, "Template": week, "Left_Index": l_idx, "Right_Index": r_idx, "Homology_Prob": boot_probs[t_idx]})
        
        ari_meta.update({'metric': metric, 'time': week})
        ari_rows.append(ari_meta)

# 2. Convert collected records into DataFrames
df_ari = pd.DataFrame(ari_rows)
df_ari['p_adj'] = multipletests(df_ari['p_value'], method='fdr_bh')[1]
df_ari['Significance'] = df_ari['p_adj'].apply(star_significance)
df_ari.to_csv(f"ari_permutation_results_nboot{N_BOOT}.csv", index=False)
ari_data = {m: df_ari[df_ari['metric'] == m].sort_values(by='time')[['Observed_ARI', 'p_adj']].values.tolist() for m in METRICS}
ordered_labels = [val for pair in zip([t+'_L' for t in LABELS], [t+'_R' for t in LABELS]) for val in pair]


print("Done with ARI and Homology computations. Now proceeding to plotting...")
cols = LABELS
radar_data_df = pd.DataFrame(columns=['Metric', 'Template'] + cols)
for week in WEEKS:
    for metric in METRICS:
        radar_data_df.loc[len(radar_data_df)] = [metric, week] + radar_data[week][metric]

print("Radar Data for Homology Probabilities:")
radar_data_df['Mean'] = radar_data_df[cols].mean(axis=1)
print(radar_data_df)

# =========================================
# === 4. PLOTTING =========================
# =========================================

# --- UPDATED FONT SIZES (Larger) ---
FS_TITLE = int(28 * 1.33)
FS_AXIS = int(26 * 1.33)
FS_TICK = int(24 * 1.33)
FS_LEGEND = int(24 * 1.33)
FS_TEXT = int(14 * 1.33)
FS_ARI_LABEL = int(22 * 1.33)

fig = plt.figure(figsize=(22, 24)) 
gs = gridspec.GridSpec(3, 3, height_ratios=[1.2, 1.2, 1.3], hspace=0.45, wspace=0.35)

ax_ridge = fig.add_subplot(gs[0:2, 0]) # Spans across two vertical grid blocks

df_dists = get_correlation_distributions()
group_order = [f"{m} (Week {t})" for m in METRICS for t in [33, 36, 39]]
df_dists['Group'] = pd.Categorical(df_dists['Group'], categories=group_order, ordered=True)
palette_dict = {f"{m} (Week {t})": METRIC_COLORS[m] for m in METRICS for t in [33, 36, 39]}

y_positions = []
current_y = 0
for i in range(len(group_order) - 1, -1, -1):
    y_positions.append(current_y)
    if i > 0:
        current_metric = group_order[i].split(" ")[0]
        next_metric = group_order[i-1].split(" ")[0]
        if current_metric != next_metric:
            current_y += 1.7  
        else:
            current_y += 0.85 
y_positions = y_positions[::-1] 

for i, group_name in enumerate(group_order):
    y_base = y_positions[i]
    color = palette_dict[group_name]
    metric = group_name.split(" ")[0]
    time = int(group_name.split(" ")[2].strip(")"))
    
    x_data = df_dists[df_dists['Group'] == group_name]['Spearman_R'].dropna().values
    kde = stats.gaussian_kde(x_data)
    x_grid = np.linspace(-0.6, 1.1, 500) 
    density = kde(x_grid)
    density_scaled = (density / density.max()) * 1.0 
    
    ax_ridge.fill_between(x_grid, y_base, y_base + density_scaled, color=color, alpha=0.5, zorder=i)
    ax_ridge.plot(x_grid, y_base + density_scaled, color="white", lw=1.5, zorder=i)
    
    box_pos = y_base + 0.20 
    bplot = ax_ridge.boxplot(
        x_data, vert=False, positions=[box_pos], widths=0.15, notch=True,          
        patch_artist=True, showfliers=False, zorder=100           
    )
    for patch in bplot['boxes']:
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_alpha(0.9)
        patch.set_linewidth(1)
    for median in bplot['medians']:
        median.set_color('white')
        median.set_linewidth(2.5) 
    for whisker in bplot['whiskers']:
        whisker.set_color('black')
        whisker.set_linewidth(1.5)
    for cap in bplot['caps']:
        cap.set_color('black')
        cap.set_linewidth(1.5)
    
    if time == 36:
        label_text = f"{metric}      Week {time}"
    else:
        label_text = f"Week {time}"
        
    ax_ridge.text(-0.65, box_pos, label_text, color=color, ha='right', va='center', fontsize=(FS_TICK - 3))

ax_ridge.set_yticks([])
ax_ridge.set_yticklabels([])
ax_ridge.spines['left'].set_visible(False)
ax_ridge.spines['right'].set_visible(False)
ax_ridge.spines['top'].set_visible(False)
ax_ridge.spines['bottom'].set_visible(True)
ax_ridge.set_xlabel("Global Covariance \n(Spearman $\\rho$)", fontsize=FS_AXIS)
ax_ridge.tick_params(axis='x', labelsize=(FS_TICK - 3))

# --- ROW 1, COLS 1-2: PANEL A (Network Dimensionality Trajectory) ---
ax_scatter = fig.add_subplot(gs[0, 1:])
eigen_results = pd.read_csv(f"metrics_bootstrap_permutation_{N_BOOT}boot_{N_PERM}perm.csv")
scatter_df = eigen_results.sort_values(by=['Metric', 'Template'])
marker_map = {
    "33": "o",   # circle (AD)
    "36": "D",   # diamond (intermediate)
    "39": "^"    # triangle (MD)
}

for metric in METRICS:
    m_data = scatter_df[scatter_df['Metric'] == metric]
    x = m_data['PC1'].values
    y = m_data['Entropy'].values
    templates = m_data['Template'].values
    color = METRIC_COLORS[metric]
    
    # Matching linewidth (3) and marker style (triangle)
    ax_scatter.plot(x, y, color=color, lw=3, alpha=0.8, zorder=1)
    for xi, yi, t in zip(x, y, templates):
        ax_scatter.scatter(xi, yi, marker=marker_map[str(t)], color=color, s=180, edgecolor='black', linewidth=1)
        if metric == 'AD' and t == 33:
            ax_scatter.text(xi, yi*(0.95), f"33w", color='black', ha='center', va='center', fontsize=(FS_TICK - 3), transform=ax_scatter.transData)
        elif metric == 'MD' and t == 39:
            ax_scatter.text(xi*(0.95), yi, f"39w", color='black', ha='left', va='center', fontsize=(FS_TICK - 3), transform=ax_scatter.transData)
    ax_scatter.text(x[-1]*(1+ 0.0125/8), y[-1], f" {metric}", color=color, ha='left', va='center', fontsize=(FS_TICK - 3), transform=ax_scatter.transData)

ax_scatter.set_xlabel("Network Integration (PC1 Variance Explained)", fontsize=(FS_AXIS-5))
ax_scatter.set_ylabel("Network Dimensionality\n(Shannon Entropy)", fontsize=(FS_AXIS-5))
ax_scatter.tick_params(axis='both', labelsize=(FS_TICK - 3))
ax_scatter.grid(True, linestyle='-', alpha=0.3, color='lightgray')
ax_scatter.spines['top'].set_visible(False)
ax_scatter.spines['right'].set_visible(False)
# Add legend for marker shapes
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='33 Weeks', markerfacecolor='gray', markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='D', color='w', label='36 Weeks', markerfacecolor='gray', markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='^', color='w', label='39 Weeks', markerfacecolor='gray', markersize=10, markeredgecolor='black')
]

ax_scatter.legend(
    handles=legend_elements,
    title="Template Age",
    fontsize=(FS_LEGEND - 4),
    title_fontsize=(FS_LEGEND - 2),
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
    edgecolor='black',
    framealpha=0.9,
    ncol=1
)

# --- ROW 2, COL 1: ANATOMICAL RENDERING INSET ---
ax_pic = fig.add_subplot(gs[1, 1])
ax_pic.text(0.5, 0.5, "[Insert Anatomical Fiber Map\nHere (Ventral/Dorsal/Comm)]", 
            ha='center', va='center', fontsize=FS_TEXT, color='darkslategray', weight='bold',
            bbox=dict(facecolor='whitesmoke', edgecolor='gray', boxstyle='round,pad=0.5'))
ax_pic.axis('off')


# --- ROW 2, COL 2: PANEL C (Adjusted Rand Index Plot) ---
ax_ari = fig.add_subplot(gs[1, 2])
if not sheet0.empty:
    for metric in METRICS:
        y_vals = [x[0] for x in ari_data[metric]]
        p_vals = [x[1] for x in ari_data[metric]]
        color = COLOR_MAP_METRICS[metric]
        
        ax_ari.plot(WEEKS, y_vals, color=color, label=metric, linewidth=3, alpha=0.8)
        for x, y, p in zip(WEEKS, y_vals, p_vals):
            face = color if p <= 0.05 else 'white'
            ax_ari.plot(x, y, marker='o', markersize=10, color=face, markeredgecolor=color, markeredgewidth=2.5)
        
        # Text label on the right of the last point (Week 39)
        y_val_dict = {'FA': y_vals[-1], 'MD': y_vals[-1]*1.05, 'RD': y_vals[-1], 'AD': y_vals[-1]*0.95}
        ax_ari.text(WEEKS[-1]*(1+0.0125/8),y_val_dict[metric], f" {metric}", color=color, ha='left', va='center', fontsize=(FS_TICK-3), transform=ax_ari.transData)

ax_ari.set_xticks(WEEKS)
ax_ari.set_xticklabels([f"Week {w}" for w in WEEKS], fontsize=(FS_TICK - 3))
ax_ari.tick_params(axis='y', labelsize=(FS_TICK - 3))
ax_ari.set_ylabel("Adjusted Rand Index", fontsize=FS_AXIS)
ax_ari.grid(True, linestyle='--', alpha=0.5)
ax_ari.set_ylim(-0.1, 1.1)
ax_ari.spines['top'].set_visible(False)
ax_ari.spines['right'].set_visible(False)

# Add a legend for closed circles (significant) vs open circles (non-significant)
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='p ≤ 0.05', markerfacecolor='gray', markersize=10, markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label='p > 0.05', markerfacecolor='white', markersize=10, markeredgecolor='black')
]
ax_ari.legend(
    handles=legend_elements,
    title="Significance",
    fontsize=(FS_LEGEND - 4),
    title_fontsize=(FS_LEGEND - 2),
    loc='upper left',
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
    edgecolor='black',
    framealpha=0.9,
    ncol=1
)



# ==============================================================================
# LOWER HALF PANELS (ROWS 3 & 4): HORIZONTAL CHRONOLOGICAL BASELINES
# ==============================================================================

# --- ROW 3: RD DENDROGRAMS (PANEL D) ---
dendrogram_ylim = max_rd_distance * 1.1 if max_rd_distance > 0 else 1.0

if not sheet0.empty:
    for i, week in enumerate(WEEKS):
        ax = fig.add_subplot(gs[2, i])
        Z = rd_linkages[week]
        aus = rd_node_aus[week]
        
        with plt.rc_context({'lines.linewidth': 2.5}):
            dend = hierarchy.dendrogram(Z, ax=ax, orientation='top', 
                                        labels=ordered_labels, leaf_rotation=45, 
                                        color_threshold=0, above_threshold_color='black')
        
        # ax.set_ylim(0, dendrogram_ylim)
        
        # for x_coords, y_coords in zip(dend['icoord'], dend['dcoord']):
        #     height = y_coords[1] 
        #     x_center = 0.5 * sum(x_coords[1:3])
        #     idx = np.argmin(np.abs(Z[:, 2] - height))
        #     val = float(aus.get(idx, 0))
        #     ha = 'center'
        #     if val >= 0 and height > 0.01: 
        #         ax.text(x_center, height, f"{round(val)}%", 
        #                 ha=ha, va='bottom', fontsize=FS_TEXT, color='black', fontweight='bold',
        #                 bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.9, ec='none'))

        nodes = []
        for x_coords, y_coords in zip(dend['icoord'], dend['dcoord']):
            height = y_coords[1]
            x_center = 0.5 * sum(x_coords[1:3])
            idx = np.argmin(np.abs(Z[:, 2] - height))
            val = float(aus.get(idx, 0))
            
            if val >= 0 and height > 0.01:
                nodes.append({'x': x_center, 'y': height, 'val': val})

        # 2. Define collision thresholds (in data coordinates)
        x_threshold = (max(n['x'] for n in nodes) - min(n['x'] for n in nodes)) * 0.03
        y_threshold = dendrogram_ylim * 0.04

        # Sort nodes by height so we evaluate bottom-up
        nodes.sort(key=lambda n: n['y'])

        # 3. Plot with adaptive ha and x-offset
        ax.set_ylim(0, dendrogram_ylim)

        nodes = nodes[::-1]
        for n1, node in enumerate(nodes):
            ha = 'center'
            x_pos = node['x']
            y_pos = node['y']
            
            # Check for collisions with other nodes
            for n2, other in enumerate(nodes):
                if n1 == n2:
                    continue
                if abs(node['y'] - other['y']) < y_threshold and abs(node['x'] - other['x']) < x_threshold:
                    # Shift left if this node is to the left of the collision partner
                    if node['x'] <= other['x']:
                        ha = 'right'
                        x_pos -= x_threshold * 0.5
                    else:
                        ha = 'left'
                        x_pos += x_threshold * 0.5
                    break

            ax.text(
                x_pos, y_pos, f"{round(node['val'])}%",
                ha=ha, va='bottom', fontsize=FS_TEXT, color='black', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.9, ec='none')
            )

        xtick_labels = ax.get_xticklabels()
        for lbl in xtick_labels:
            txt = lbl.get_text()
            base = txt.rsplit('_', 1)[0]
            grp = TRACT_NORM.get(base)
            lbl.set_color(ANAT_COLORS[grp])  
            lbl.set_fontsize((FS_TICK-10))
            lbl.set_fontweight('bold')
            lbl.set_ha('right') 
        
        ax.text(0.5, 1.05, f"Week {week}", transform=ax.transAxes, ha='center', fontsize=FS_AXIS, fontweight='bold')
        
        if i == 0:
            ax.set_ylabel("RD Distance (1 - ρ)", fontsize=FS_AXIS)
        else:
            ax.set_yticklabels([])

        ax.tick_params(axis='y', labelsize=(FS_TICK-3))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # if i == 1:
        #     metric_handles = [mpatches.Patch(color=COLOR_MAP_METRICS[m], label=m) for m in METRICS]
        #     ax.legend(
        #         handles=metric_handles, 
        #         loc='upper center', 
        #         bbox_to_anchor=(0.5, -0.25), 
        #         ncol=8,                  
        #         fontsize=FS_LEGEND, 
        #         frameon=False,
        #         columnspacing=1.0,       
        #         handletextpad=0.5
        #     )

        if i == 2:
            anat_keys = [1, 2, 3]  
            anat_handles = [mpatches.Patch(color=ANAT_COLORS[k], label=ANAT_NAMES[k]) for k in anat_keys]
            ax.legend(
                handles=anat_handles, 
                loc='center left', 
                bbox_to_anchor=(1.02, 0.5),
                ncol=1,                  
                fontsize=FS_LEGEND, 
                frameon=False,
                columnspacing=1.0,       
                handletextpad=0.5
            )


# --- ROW 4: SPIDER PLOTS (PANEL E) ---
# radar_angles = np.linspace(0, 2*np.pi, len(LABELS), endpoint=False).tolist()
# radar_angles += radar_angles[:1]
# axis_angle_deg = 330
# axis_angle_rad = np.deg2rad(axis_angle_deg)

# if not sheet0.empty:
#     for i, week in enumerate(WEEKS):
#         ax = fig.add_subplot(gs[3, i], polar=True)
        
#         for metric in METRICS:
#             values = radar_data[week][metric]
#             values += values[:1]
#             c = COLOR_MAP_METRICS[metric]
#             ax.plot(radar_angles, values, color=c, linewidth=2.5, label=metric if i==1 else "")
#             ax.fill(radar_angles, values, color=c, alpha=0.03)
            
#         ax.set_ylim(0, 1.05)
#         ax.plot([axis_angle_rad, axis_angle_rad], [0, 1], color='gray', linestyle='--', linewidth=1.2)
#         ax.set_rlabel_position(axis_angle_deg)
#         ax.set_yticks([0.5, 1.0])
#         ax.set_yticklabels(['0.5', '1.0'], fontsize=(FS_TICK-3), color='black', fontweight='bold')
        
#         if i == 0:
#             ax.text(axis_angle_rad, 1.4, "Bootstrap\nProbability", 
#                     ha='left', va='center', fontsize=FS_AXIS, color='black', style='italic')

#         ax.set_xticks(radar_angles[:-1])
#         ax.set_xticklabels(LABELS, fontsize=(FS_TICK-3))
#         ax.tick_params(axis='x', pad=15)
        
#         if i == 1:


# ref_ax = gs[2, 2].get_position(fig)
# # Add a legend for anatomical groups
# anat_legend_ax = fig.add_axes([ref_ax.x0 + 0.5, ref_ax.y0 + 0.5, 0.2, 0.05])
# anat_legend_ax.axis('off')


plt.subplots_adjust(top=0.95, bottom=0.08, left=0.08, right=0.95)
plt.savefig("ARI_Updated.png", dpi=600, bbox_inches='tight')
print("Figure saved as 'ARI_Updated.png'")

# === FONT SIZES ===
FS_TITLE = 30
FS_AXIS = 22
FS_TICK = 18
FS_LEGEND = 20
FS_TEXT = 13


color_dict = {'FA': 'OrRd_r', 'MD': 'PuBu_r', 'RD': 'RdPu_r', 'AD': 'YlGn_r'}
for metric in METRICS:
    fig, axes = plt.subplots(2, 3, figsize=(18, 12)) 
    axes_flat = axes.flatten() 
    
    # --- PRE-CALCULATION PASS (To find Max Y-Limit) ---
    max_dendro_y = 0
    temp_linkages = {}
    
    for week in WEEKS:
        l_labs = [metric + '_' + m + '_L' for m in LABELS]
        r_labs = [metric + '_' + m + '_R' for m in LABELS]
        labs = [val for pair in zip(l_labs, r_labs) for val in pair]
        
        data_week_metric = sheet0[sheet0['Template'] == week]
        data_week_metric = data_week_metric[labs]
        
        corr = data_week_metric.corr(method='spearman')
        dist_matrix = 1 - corr
        dist_matrix.fillna(0, inplace=True)
        
        Z = hierarchy.linkage(sq(dist_matrix.values), method='average')
        temp_linkages[week] = (Z, dist_matrix, data_week_metric, labs)
        
        current_max = Z[:, 2].max()
        if current_max > max_dendro_y:
            max_dendro_y = current_max
            
    dendro_ylim_top = max_dendro_y * 1.1
    
    # --- PLOTTING PASS ---
    for i, week in enumerate(WEEKS):
        k_clusters = 3 
        if i >= len(axes_flat): break
        ax = axes_flat[i]
        
        Z, dist_matrix, data_week_metric, labs = temp_linkages[week]
        
        # Clean labels (Remove {metric}_ prefix)
        renamed_labels = [label.replace(f"{metric}_", "") for label in labs]
        
        # 1. Plot Heatmap
        sns.heatmap(dist_matrix, ax=ax, cmap=color_dict[metric], vmin=0, vmax=1, cbar=False,
                    xticklabels=renamed_labels, yticklabels=renamed_labels)
        
        # INCREASE HEATMAP LABEL SIZE (Using FS_TICK)
        ax.tick_params(axis='both', which='major', labelsize=FS_TICK)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_title(f"Week {week} {metric}", fontsize=FS_TITLE)

        # --- COLOR HEATMAP LABELS ---
        # Iterate over both x and y axis labels to color them
        for axis in [ax.xaxis, ax.yaxis]:
            for lbl in axis.get_ticklabels():
                txt = lbl.get_text()
                base = txt.rsplit('_', 1)[0]
                grp = TRACT_NORM.get(base)
                color = ANAT_COLORS.get(grp, 'black')
                lbl.set_color(color)
        # ----------------------------

        c, coph_dists = hierarchy.cophenet(Z, sq(dist_matrix))

        # 3. Calculate AUs, Node Support
        _, pv_results, _, _ = process_clustering_metric_week(data_week_metric, metric, week)
        node_aus = pv_results['Node_AU']
        node_supports = pv_results['Node_Supports']

        # 5. Plot Dendrogram
        ax_dendro = axes_flat[i + 3]
        
        dend = hierarchy.dendrogram(
            Z, 
            labels=renamed_labels, 
            ax=ax_dendro, 
            orientation='top', 
            color_threshold=0, 
            above_threshold_color='black' 
        )

        # # Annotate Nodes with Bootstrap % (Using FS_TEXT)
        # for x_coords, y_coords in zip(dend['icoord'], dend['dcoord']):
        #     height = y_coords[1] 
        #     x_center = 0.5 * sum(x_coords[1:3])
        #     idx = np.argmin(np.abs(Z[:, 2] - height))
        #     val = float(node_aus.get(idx, 0))

        #     ha = 'center'

        #     if val >= 0 and height > 0.01: 
        #         ax_dendro.text(x_center, height, f"{round(val)}%", 
        #                 ha=ha, va='bottom', fontsize=FS_TEXT, color='black', fontweight='bold',
        #                 bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.7, ec='none'))

        nodes = []
        for x_coords, y_coords in zip(dend['icoord'], dend['dcoord']):
            height = y_coords[1]
            x_center = 0.5 * sum(x_coords[1:3])
            idx = np.argmin(np.abs(Z[:, 2] - height))
            val = float(node_aus.get(idx, 0))
            
            if val >= 0 and height > 0.01:
                nodes.append({'x': x_center, 'y': height, 'val': val})

        # 2. Define collision thresholds (in data coordinates)
        x_threshold = (max(n['x'] for n in nodes) - min(n['x'] for n in nodes)) * 0.03
        y_threshold = dendrogram_ylim * 0.04

        # Sort nodes by height so we evaluate bottom-up
        nodes.sort(key=lambda n: n['y'])
        nodes = nodes[::-1]
        for n1, node in enumerate(nodes):
            ha = 'center'
            x_pos = node['x']
            y_pos = node['y']
            
            # Check for collisions with other nodes
            for n2, other in enumerate(nodes):
                if n1 == n2:
                    continue
                if abs(node['y'] - other['y']) < y_threshold and abs(node['x'] - other['x']) < x_threshold:
                    # Shift left if this node is to the left of the collision partner
                    if node['x'] <= other['x']:
                        ha = 'right'
                        x_pos -= x_threshold * 0.5
                    else:
                        ha = 'left'
                        x_pos += x_threshold * 0.5
                    break

            ax_dendro.text(
                x_pos, y_pos, f"{round(node['val'])}%",
                ha=ha, va='bottom', fontsize=FS_TEXT, color='black', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.9, ec='none')
            )

        # Color the Leaves & Adjust Size (Using FS_TICK)
        ax_dendro.set_xticklabels(ax_dendro.get_xticklabels(), rotation=45, ha='right')
        x_labels = ax_dendro.get_xticklabels()

        # Add text in the top right the size of FS_TICK that says c={coph_dists:.3f}
        ax_dendro.text(0.95, 0.95, f"c = {c:.3f}", transform=ax_dendro.transAxes, ha='right', va='top', fontsize=FS_TICK, color='black')
        
        for lbl in x_labels:
            txt = lbl.get_text()
            base = txt.rsplit('_', 1)[0]
            grp = TRACT_NORM.get(base)
            color = ANAT_COLORS.get(grp, 'black')
            lbl.set_color(color)
            # INCREASE SIZE
            lbl.set_fontsize(FS_TICK) 
        
        # Adjust Y-axis ticks size
        ax_dendro.tick_params(axis='y', labelsize=FS_TICK)
            
        # Set dynamic Y-lim (0 to max of the three trees)
        ax_dendro.set_ylim(0, dendro_ylim_top)
        # Using FS_AXIS for label
        ax_dendro.set_ylabel("Correlational Distance (1 - ρ)", fontsize=FS_AXIS)
        
    norm = plt.Normalize(vmin=0, vmax=1)
    sm = plt.cm.ScalarMappable(cmap=color_dict[metric], norm=norm)
    sm.set_array([]) 
    fig.subplots_adjust(right=0.9, wspace=0.3, hspace=0.3)
    target_ax = axes[0, 2]
    pos = target_ax.get_position()
    cbar_ax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.02, pos.height])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    # Using FS_AXIS for colorbar label
    cbar.set_label("Correlational Distance (1 - ρ) →", fontsize=FS_AXIS, labelpad=15)
    # Adjust Colorbar tick size
    cbar.ax.tick_params(labelsize=FS_TICK)

    target_ax = axes[1, 2]
    pos = target_ax.get_position()
    anat_ax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.02, pos.height])
    anat_ax.axis('off')
    anat_keys = [1, 2, 3]  
    anat_handles = [mpatches.Patch(color=ANAT_COLORS[k], label=ANAT_NAMES[k]) for k in anat_keys]    
    anat_ax.legend(
        handles=anat_handles, 
        loc='center left', 
        ncol=1,                  
        fontsize=FS_LEGEND, 
        frameon=False,
        columnspacing=1.0,       
        handletextpad=0.5
    )

    plt.savefig(f"Dendrogram_Heatmap_{metric}.png", dpi=600, bbox_inches='tight')
    print(f"Saved Dendrogram & Heatmap for {metric} as 'Dendrogram_Heatmap_{metric}.png'")
