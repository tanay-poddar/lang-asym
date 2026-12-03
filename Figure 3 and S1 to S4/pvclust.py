import numpy as np
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd
import scipy.stats as stats
from joblib import Parallel, delayed
import joblib
from contextlib import contextmanager
from tqdm import tqdm, trange
from scipy.stats import spearmanr, rankdata
import warnings

def dist_pvclust(x, method="correlation"):
    """
    Calculate distance matrix. 
    x: (n_samples, n_features)
    """
    if method in ("correlation", "abscor"):
        dist_mat = ssd.pdist(x, metric='correlation')
    elif method in ("spearman", "absspearman"):
        ranks = np.apply_along_axis(rankdata, 1, x)
        dist_mat = ssd.pdist(ranks, metric='correlation')
    elif method == "uncentered":
        dist_mat = ssd.pdist(x, metric='cosine') # 1 - uncentered correlation (cosine similarity)
    else:
        dist_mat = ssd.pdist(x, metric=method)

    if method in ("abscor", "absspearman"):
        corr = np.clip(1.0 - dist_mat, -1.0, 1.0)
        dist_mat = 1.0 - np.abs(corr)
        
    return dist_mat

def hc2split(Z, n_obs):
    """
    Convert scipy linkage matrix Z to cluster member patterns.
    Returns a list of sets, where each set contains the indices of the original observations.
    """
    clusters = {i: [i] for i in range(n_obs)}
    patterns = []
    
    for i, row in enumerate(Z):
        c1, c2 = int(row[0]), int(row[1])
        new_cluster = clusters[c1] + clusters[c2]
        new_cluster.sort()
        clusters[n_obs + i] = new_cluster
        
        # Create a binary pattern string equivalent to R's hc2split pattern
        pattern_array = np.zeros(n_obs, dtype=int)
        pattern_array[new_cluster] = 1
        pattern_str = "".join(pattern_array.astype(str))
        patterns.append((pattern_str, new_cluster))
        
    return patterns

def boot_hclust(r, data, object_patterns, method_dist, method_hclust, nboot, rng=None):
    """
    Perform bootstrap resampling for a specific scale 'r'.
    data: (n_samples, n_features)
    """
    n = data.shape[1] # Resample features (columns) to evaluate row clusters
    size = int(np.round(n * r))
    if size == 0:
        raise ValueError("Invalid scale parameter (r)")
    
    actual_r = size / n
    
    # Initialize edge counts based on original hierarchical clustering patterns
    edge_cnt = {pat[0]: 0 for pat in object_patterns}
    
    for _ in trange(nboot, desc="Bootstrap", leave=False):
        # Bootstrap sample of features
        if rng is not None:
            smpl = rng.choice(n, size, replace=True)
        else:
            smpl = np.random.choice(n, size, replace=True)
        boot_data = data[:, smpl]
        
        try:
            distance = dist_pvclust(boot_data, method=method_dist)
            if np.all(np.isfinite(distance)):
                Z_boot = sch.linkage(distance, method=method_hclust)
                boot_patterns = hc2split(Z_boot, data.shape[0])
                
                # Count occurrences of original splits in the bootstrap tree
                boot_pat_strs = set([p[0] for p in boot_patterns])
                for pat_str in edge_cnt.keys():
                    if pat_str in boot_pat_strs:
                        edge_cnt[pat_str] += 1
        except Exception:
            pass # Equivalent to na.flag in R, omitting invalid matrices
            
    return {'edges_cnt': edge_cnt, 'r': actual_r, 'nboot': nboot, 'size': size}

def msfit(bp, r, nboot):
    """
    Curve fitting for multiscale bootstrap resampling.
    bp: array of bootstrap probabilities
    r: array of scale factors
    nboot: array of bootstrap replicate counts
    """
    bp = np.array(bp)
    r = np.array(r)
    nboot = np.array(nboot)
    
    min_use = 3
    eps = 0.001
    
    use = (bp > eps) & (bp < 1 - eps)
    
    result = {
        'p': {'si': 0.0, 'au': 0.0, 'bp': 0.0},
        'se': {'si': 0.0, 'au': 0.0, 'bp': 0.0},
        'coef': {'v': 0.0, 'c': 0.0},
        'pchi': 1.0
    }
    
    if np.sum(use) < min_use:
        if np.mean(bp) < 0.5:
            return result
        else:
            result['p'] = {'si': 1.0, 'au': 1.0, 'bp': 1.0}
            return result
            
    bp_use = bp[use]
    r_use = r[use]
    nboot_use = nboot[use]
    
    # z-values
    zz = -stats.norm.ppf(bp_use)
    # Variances
    vv = ((1 - bp_use) * bp_use) / ((stats.norm.pdf(zz)**2) * nboot_use)
    
    # Design matrix X: [sqrt(r), 1/sqrt(r)]
    X = np.column_stack((np.sqrt(r_use), 1 / np.sqrt(r_use)))
    
    # Weighted least squares (lsfit without intercept)
    W = np.diag(1 / vv)
    try:
        # (X^T W X)^-1 X^T W zz
        XtW = X.T @ W
        coef = np.linalg.inv(XtW @ X) @ (XtW @ zz)
    except np.linalg.LinAlgError:
        if np.mean(bp) >= 0.5:
            result['p'] = {'si': 1.0, 'au': 1.0, 'bp': 1.0}
        return result
        
    result['coef']['v'] = coef[0]
    result['coef']['c'] = coef[1]
    
    z_au = coef[0] - coef[1]
    z_bp = coef[0] + coef[1]
    
    p_au = stats.norm.cdf(-z_au)
    p_bp = stats.norm.cdf(-z_bp)
    
    d0 = stats.norm.cdf(-coef[1])
    p_iau = stats.norm.cdf(z_au)
    
    if d0 > 0:
        p_si = 1 - p_iau / d0
    else:
        p_si = 0
        
    p_si = np.clip(p_si, 0, 1)
    
    result['p']['au'] = p_au
    result['p']['bp'] = p_bp
    result['p']['si'] = p_si
    
    # Calculate Standard Errors
    try:
        V = np.linalg.inv(X.T @ (X / vv[:, None]))
        vz_au = np.array([1, -1]) @ V @ np.array([1, -1])
        vz_bp = np.array([1, 1]) @ V @ np.array([1, 1])
        
        if 0 < p_si < 1:
            d1 = stats.norm.pdf(z_au) / d0
            d2 = p_iau * stats.norm.pdf(coef[1]) / (d0**2)
            h_si = np.array([d1, -d1 + d2])
            v_si = h_si @ V @ h_si
        else:
            v_si = 0
            
        result['se']['au'] = stats.norm.pdf(z_au) * np.sqrt(vz_au)
        result['se']['bp'] = stats.norm.pdf(z_bp) * np.sqrt(vz_bp)
        result['se']['si'] = np.sqrt(v_si)
    except np.linalg.LinAlgError:
        pass
        
    # Chi-square test for fit
    residuals = zz - (X @ coef)
    rss = np.sum((residuals**2) / vv)
    df = np.sum(use) - 2
    if df > 0:
        result['pchi'] = stats.chi2.sf(rss, df)
        
    return result

class PvClust:
    def __init__(self, method_hclust="average", method_dist="correlation", 
                 nboot=1000, r=np.arange(0.5, 1.5, 0.1), parallel=False, n_jobs=-1, iseed=None):
        self.method_hclust = method_hclust
        self.method_dist = method_dist
        self.nboot = nboot
        self.r = r
        self.n_jobs = n_jobs
        self.iseed = iseed
        self.parallel = parallel

        np.random.seed(self.iseed) if self.iseed is not None else None
        

    def fit(self, data):
        """
        data: (n_observations, n_features). 
        To cluster variables as in standard R pvclust, transpose your dataset first.
        """
        if self.iseed is not None:
            ss = np.random.SeedSequence(self.iseed)
            child_seeds = [
                np.random.default_rng(s) for s in ss.spawn(len(self.r))
            ]
        else:
            child_seeds = [None] * len(self.r)
            
        n_obs = data.shape[0]
        
        # Original clustering
        distance = dist_pvclust(data, method=self.method_dist)
        self.Z_ = sch.linkage(distance, method=self.method_hclust)
        self.patterns_ = hc2split(self.Z_, n_obs)
        
        # Multiscale bootstrap
        if self.parallel:
            # Use a context manager to report progress from joblib workers
            @contextmanager
            def tqdm_joblib(tqdm_object):
                """Context manager to patch joblib to report into tqdm."""
                class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
                    def __call__(self, *args, **kwargs):
                        tqdm_object.update(n=1)
                        return super().__call__(*args, **kwargs)

                old = joblib.parallel.BatchCompletionCallBack
                joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
                try:
                    yield tqdm_object
                finally:
                    joblib.parallel.BatchCompletionCallBack = old
                    tqdm_object.close()

            with tqdm_joblib(tqdm(total=len(self.r), desc="scales", leave=False)):
                boot_results = Parallel(n_jobs=self.n_jobs)(
                    delayed(boot_hclust)(scale, data, self.patterns_, 
                                         self.method_dist, self.method_hclust, self.nboot, rng=rng)
                    for scale, rng in zip(self.r, child_seeds)
                )
        else:
            boot_results = [
                boot_hclust(scale, data, self.patterns_, 
                            self.method_dist, self.method_hclust, self.nboot)
                for scale in tqdm(self.r, desc="scales", leave=False)
            ]
        
        # Merge results
        n_edges = len(self.patterns_)
        rl = len(self.r)
        
        edges_cnt = np.zeros((n_edges, rl))
        r_vals = np.zeros(rl)
        nboot_vals = np.zeros(rl)
        
        for j, res in enumerate(boot_results):
            r_vals[j] = res['r']
            nboot_vals[j] = res['nboot']
            for i, pat in enumerate(self.patterns_):
                edges_cnt[i, j] = res['edges_cnt'][pat[0]]
                
        edges_bp = edges_cnt / nboot_vals
        
        # Fit models for each edge
        self.edges_ = []
        for i in range(n_edges):
            fit_res = msfit(edges_bp[i, :], r_vals, nboot_vals)
            self.edges_.append(fit_res)
            
        return self

# Example Usage:
# data = np.random.rand(20, 100) # 20 genes/observations, 100 samples/features
# pv = PvClust(nboot=1000, n_jobs=-1, method_dist="correlation")
# pv.fit(data)
# 
# # Extract AU and BP p-values for the first split
# print(pv.edges_[0]['p']['au'], pv.edges_[0]['p']['bp'])