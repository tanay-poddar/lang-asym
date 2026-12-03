import pandas as pd
import numpy as np
import os
import csv
import time
import pickle
from tqdm import tqdm, trange
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneOut, ParameterGrid, cross_val_predict
from sklearn.pipeline import Pipeline, clone
from sklearn.utils import resample
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.compose import TransformedTargetRegressor, ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVR

# --- 1. SETTINGS & DATA PREP ---
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
rerun_nested_cv = True # Set to False to skip the LOOCV and go straight to permutation testing (if results already exist)

class ConfoundRegressor(BaseEstimator, TransformerMixin):
    '''A transformer that regresses out confounding variables from brain features.'''       
    def __init__(self, confound_indices, target_indices):
        self.confound_indices = confound_indices
        self.target_indices = target_indices
        self.model = LinearRegression()
        
    def fit(self, X, y=None):
        if len(self.confound_indices) == 0: return self
        C = X[:, self.confound_indices]
        Y_brain = X[:, self.target_indices]
        self.model.fit(C, Y_brain)
        return self

    def transform(self, X):
        if len(self.confound_indices) != 0:
            X_cleaned = X.copy()
            C = X[:, self.confound_indices]
            expected_brain = self.model.predict(C)
            X_cleaned[:, self.target_indices] -= expected_brain
        else:
            X_cleaned = X.copy()
        keep_indices = [i for i in range(X.shape[1]) if i not in self.confound_indices]
        return X_cleaned[:, keep_indices]

def concordance_correlation_coefficient(y_true, y_pred):
    cor = np.corrcoef(y_true, y_pred)[0, 1]
    mean_true, mean_pred = np.mean(y_true), np.mean(y_pred)
    var_true, var_pred = np.var(y_true), np.var(y_pred)
    sd_true, sd_pred = np.std(y_true), np.std(y_pred)
    numerator = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred)**2
    if denominator == 0: return 0 
    return numerator / denominator

def pearson_r(y_true, y_pred):
    return np.corrcoef(y_true, y_pred)[0, 1]

population_standardize = lambda y: (y - 100.0) / 15.0 # Function to standardize scores based on population mean and SD (e.g., IQ scores with mean=100, SD=15)
population_inverse = lambda y_scaled: (y_scaled * 15.0) + 100.0 # Inverse function to convert standardized scores back to original scale
pop_scaler = FunctionTransformer(func=population_standardize, inverse_func=population_inverse)

# --- DIRECTORY SETTINGS ---
os.chdir(r"C:\Users\tanay\OneDrive\Desktop\Huang\Asymmetry Project\All Data")
input_file = "Asymmetry All DataFrame.xlsx"

df_raw = pd.read_excel(input_file).dropna(subset=['Language'])
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if 'SubjectID' not in df_raw.columns:
    df_raw['Safe_ID'] = df_raw.index.astype(str)
else:
    df_raw['Safe_ID'] = df_raw['SubjectID'].astype(str)

metrics = ['FA', 'MD', 'RD', 'AD']
tracts = ['SLF', 'EC', 'IFO', 'UNC', 'TAP', 'CC']
strategies = ['asym'] 

# --- CONFIGURATION ---
brain_vars = [] 
confound_vars = ['DOB_age', 'Gender'] 
protected_vars = ['DOB_age', 'Gender'] 
categorical_protected_vars = ['Gender']

for strategy in strategies:
    print(f"\n" + "="*60)
    print(f"RUNNING: {strategy.upper()} (Multi-Model Evaluation)")
    print("="*60)
    
    results_file = f"nested_results_detailed_{strategy}.csv"
    
    # Feature Construction
    df = df_raw.copy()
    brain_cols = []
    for m in metrics:
        for t in tracts:
            L, R = df[f"{m}_{t}_L"], df[f"{m}_{t}_R"]
            col_name = f"{m}_{t}_{strategy}"
            if strategy == 'asym': df[col_name] = (L - R) / (L + R)
            elif strategy == 'diff': df[col_name] = L - R
            elif strategy == 'geom_mean': df[col_name] = np.sqrt(np.abs(L * R))
            brain_cols.append(col_name)

    if 'Gender' in df.columns: df['Gender'] = df['Gender'].astype('category').cat.codes # Gender Mapping: {0: 'F', 1: 'M'}
    if 'Template' in df.columns: df['Template'] = df['Template'].astype('category').cat.codes
    
    # --- BUILD MATRICES ---
    y = df['Language'].values
    subject_ids = df['Safe_ID'].values

    n_brain = len(brain_cols)
    n_confounds = len(confound_vars)
    idx_brain = list(range(0, n_brain))
    idx_protected = list(range(n_brain, n_brain + len(protected_vars)))
    idx_confounds = list(range(n_brain + len(protected_vars), n_brain + len(protected_vars) + n_confounds))

    protected_indices = {var: n_brain + i for i, var in enumerate(protected_vars)}
    scale_confound_indices = [protected_indices[var] for var in protected_vars if var not in categorical_protected_vars]
    categorical_indices = [protected_indices[var] for var in categorical_protected_vars]

    X_full = np.hstack([
        df[brain_cols].values,      # Features to clean
        df[protected_vars].values,  # Extra features to keep
        df[confound_vars].values    # Cleaners (to drop after cleaning)
    ])
    

    # --- PIPELINE ---
    brain_path = Pipeline([
        ('scale', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=RANDOM_SEED))
    ])

    pipe_template = Pipeline([
        ('deresid', ConfoundRegressor(confound_indices=idx_confounds, target_indices=idx_brain)),
        ('preprocessor', ColumnTransformer(
            transformers=[
                ('brain_processing', brain_path, idx_brain), # Process brain features with scaling + PCA
                ('confound_scale', StandardScaler(), scale_confound_indices), # Scale confounds that are not categorical
                ('categorical', 'passthrough', categorical_indices), # Keep categorical protected variables as-is (already encoded)
            ],
            remainder='drop' # Drops any columns not explicitly in the two lists above
        )),
        ('regressor', TransformedTargetRegressor(
            regressor=SVR(kernel='linear'),
            transformer=pop_scaler
        ))
    ])

    # --- MODEL GRID SELECTION ---
    grid_params = [
        {
            'regressor__regressor': [SVR(kernel='linear')],
            'regressor__regressor__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'regressor__regressor__epsilon': [0.001, 0.01, 0.05, 0.1, 0.5]
        }
    ]

    scoring_dict = {
        'ccc': make_scorer(concordance_correlation_coefficient, greater_is_better=True),
        'r2': 'r2',
        'pearson': make_scorer(pearson_r, greater_is_better=True),
        'mae': 'neg_mean_absolute_error',
        'mse': 'neg_mean_squared_error'
    }

    loo_outer = LeaveOneOut()
    
    if not rerun_nested_cv:
        print("LOOCV already completed. Skipping to permutation testing.")
    else:
        completed_ids = []
        # if os.path.exists(results_file):
        #     os.remove(results_file) # Delete to start fresh. Modify logic if resuming is needed.

        if os.path.exists(results_file):
            # Check for existing results and load completed subject IDs to avoid re-running them
            with open(results_file, 'r', newline='') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                completed_ids = [row[0] for row in reader]
        else:
            with open(results_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Subject_ID', 'Actual', 'Predicted', 
                    'Inner_CCC', 'Inner_R2', 'Inner_MAE', 'Inner_pearson',
                    'Best_Model', 'Best_Params'
                ])
                completed_ids = []

        for train_idx, test_idx in tqdm(loo_outer.split(X_full), total=len(y)):
            current_subj_id = str(subject_ids[test_idx[0]])
            if current_subj_id in completed_ids: continue

            # 1. SPLIT
            X_train, X_test = X_full[train_idx], X_full[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # 2. CUSTOM INNER OOF LOOP
            best_inner_ccc = -float('inf')
            best_inner_r2 = -float('inf')
            best_inner_mae = -float('inf')
            best_inner_pearson = -float('inf')
            best_params = None
            
            # Iterate over every combination in your parameter grid
            for params in ParameterGrid(grid_params):
                # Clone the base pipeline so we start fresh, then apply parameters
                current_pipe = clone(pipe_template)
                current_pipe.set_params(**params)
                
                # Generate Out-Of-Fold predictions for the entire inner training set.
                # cross_val_predict automatically handles the inner LOOCV splits, 
                # holds out 1 subject, predicts them, and aggregates all n=43 predictions.
                oof_preds = cross_val_predict(
                    estimator=current_pipe, 
                    X=X_train, 
                    y=y_train, 
                    cv=LeaveOneOut(), 
                    n_jobs=-1
                )
                
                # Calculate metrics ONCE on the aggregated out-of-fold predictions
                current_ccc = concordance_correlation_coefficient(y_train, oof_preds)
                current_r2 = r2_score(y_train, oof_preds)
                current_mae = mean_absolute_error(y_train, oof_preds)
                current_pearson = pearson_r(y_train, oof_preds)

                # Keep track of the highest CCC and the parameters that got us there
                if current_ccc > best_inner_ccc:  
                    best_inner_ccc = current_ccc
                    best_params = params
                    best_inner_r2 = current_r2
                    best_inner_mae = current_mae
                    best_inner_pearson = current_pearson

            best_model_pipeline = clone(pipe_template)
            best_model_pipeline.set_params(**best_params)
            best_model_pipeline.fit(X_train, y_train)
            
            # 4. PREDICT THE OUTER TEST SUBJECT
            final_pred = best_model_pipeline.predict(X_test)[0]

            # Extract the underlying chosen regressor
            best_regressor_obj = best_model_pipeline.named_steps['regressor'].regressor_
            best_model_name = type(best_regressor_obj).__name__
            raw_params = best_params
            clean_params = {k.replace('regressor__regressor__', ''): v for k, v in raw_params.items() if k != 'regressor__regressor'}
            
            # Print selection for tracking
            print(f"\nSubj {current_subj_id} -> Model: {best_model_name} \t | Params: {clean_params} | r2: {best_inner_r2:.4f} | CCC: {best_inner_ccc:.4f} | MAE: {best_inner_mae:.4f} | Pearson: {best_inner_pearson:.4f} | Pred: {final_pred:.4f} | Actual: {y_test[0]:.4f}")

            # 3. SAVE RESULTS
            max_retries = 10
            for attempt in range(max_retries):
                try:
                    with open(results_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            current_subj_id, 
                            y_test[0], 
                            final_pred,
                            best_inner_ccc, 
                            best_inner_r2, 
                            best_inner_mae,
                            best_inner_pearson,
                            best_model_name,
                            str(clean_params)
                        ])
                    break 
                except PermissionError:
                    time.sleep(2)

    print("\nModel Calculation complete.")

# Calculate the mode of the best parameters across all subjects to identify the most commonly selected model configuration
writer_results = pd.read_csv(results_file)
# param_counts = writer_results['Best_Params'].value_counts()
# mode_params = param_counts.idxmax()

observed_ccc = concordance_correlation_coefficient(writer_results['Actual'].values, writer_results['Predicted'].values)
observed_r2 = r2_score(writer_results['Actual'].values, writer_results['Predicted'].values)
observed_mae = mean_absolute_error(writer_results['Actual'].values, writer_results['Predicted'].values)
observed_pearson = pearson_r(writer_results['Actual'].values, writer_results['Predicted'].values)

print("Calculating model weights")

# alpha_value = float(mode_params.split("'alpha': ")[1].split(",")[0])
# l1_ratio_value = float(mode_params.split("'l1_ratio': ")[1].split("}")[0])
# best_modal_params = {
#     'regressor__regressor__alpha': alpha_value,
#     'regressor__regressor__l1_ratio': l1_ratio_value
# }
# C_value = float(mode_params.split("'C': ")[1].split(",")[0])
# epsilon_value = float(mode_params.split("'epsilon': ")[1].split("}")[0])
# best_modal_params = {
#     'regressor__regressor__C': C_value,
#     'regressor__regressor__epsilon': epsilon_value
# }

# Do a inner loop to find the best parameters for the full dataset using the same grid search as before
full_inner_best_ccc = -float('inf')
best_modal_params = None

#Most Commonly Selected Parameters: {'regressor__regressor': SVR(C=1000, epsilon=0.5, kernel='linear'), 'regressor__regressor__C': 10, 'regressor__regressor__epsilon': 0.001}
best_modal_params = {
    'regressor__regressor__C': 10,
    'regressor__regressor__epsilon': 0.001
}

# for params in tqdm(ParameterGrid(grid_params)):
#     print(f"Testing Parameters: {params}")
#     current_pipe = clone(pipe_template)
#     current_pipe.set_params(**params)
    
#     oof_preds = cross_val_predict(
#         estimator=current_pipe, 
#         X=X_full, 
#         y=y, 
#         cv=LeaveOneOut(), 
#         n_jobs=-1
#     )
    
#     current_ccc = concordance_correlation_coefficient(y, oof_preds)

#     if current_ccc > full_inner_best_ccc:  
#         full_inner_best_ccc = current_ccc
#         best_modal_params = params

# print(f"Most Commonly Selected Parameters: {best_modal_params}")

# Set up a permutation test to assess the significance of each of the metrics (pearson, r2, mae, ccc) for the best model configuration. This will involve shuffling the target variable and re-running the entire pipeline to create a null distribution of metric values, which can then be compared to the actual metric values to determine significance.
n_permutations = 10000
perm_checkpoint_file = f"{os.path.splitext(results_file)[0]}_permutation_metrics.pkl"
checkpoint_every = 10

permuted_metrics = {
    'ccc': [],
    'r2': [],
    'mae': [],
    'pearson': []
}

start_i = 0
if os.path.exists(perm_checkpoint_file):
    try:
        with open(perm_checkpoint_file, 'rb') as f:
            checkpoint = pickle.load(f)

        loaded_metrics = checkpoint.get('permuted_metrics', {})
        if all(k in loaded_metrics for k in permuted_metrics.keys()):
            permuted_metrics = loaded_metrics
            start_i = int(checkpoint.get('next_i', len(permuted_metrics['r2'])))
            start_i = min(start_i, n_permutations)
            print(f"Resuming permutation testing from iteration {start_i}/{n_permutations}")
    except Exception:
        print("Could not load permutation checkpoint. Starting from scratch.")

modal_pipe = clone(pipe_template)
modal_pipe.set_params(**best_modal_params)

# Run one run of LOOCV on the original data to get predictions for the observed metrics
y_pred_observed = cross_val_predict(modal_pipe, X_full, y, cv=LeaveOneOut(), n_jobs=-1)
sample_metrics = {
    'ccc': concordance_correlation_coefficient(y, y_pred_observed),
    'r2': r2_score(y, y_pred_observed),
    'mae': mean_absolute_error(y, y_pred_observed),
    'pearson': pearson_r(y, y_pred_observed)
}

print(f"Starting Permutation Testing ({n_permutations} iterations)...")

for i in tqdm(range(start_i, n_permutations), initial=start_i, total=n_permutations):
    # A. Shuffle only the target (Language scores)
    # This breaks the link between brain anatomy and clinical scores
    y_permuted = np.random.RandomState(seed=i).permutation(y)
    
    # B. Run LOOCV on the permuted data
    # cross_val_predict handles the LOOCV internally
    y_pred_perm = cross_val_predict(modal_pipe, X_full, y_permuted, cv=LeaveOneOut(), n_jobs=-1)
    
    # C. Store Null Metrics
    permuted_metrics['r2'].append(r2_score(y_permuted, y_pred_perm))
    permuted_metrics['ccc'].append(concordance_correlation_coefficient(y_permuted, y_pred_perm))
    permuted_metrics['pearson'].append(np.corrcoef(y_permuted, y_pred_perm)[0, 1])
    permuted_metrics['mae'].append(mean_absolute_error(y_permuted, y_pred_perm))

    if ((i + 1) % checkpoint_every == 0) or (i == n_permutations - 1):
        tmp_checkpoint = perm_checkpoint_file + ".tmp"
        with open(tmp_checkpoint, 'wb') as f:
            pickle.dump(
                {
                    'next_i': i + 1,
                    'permuted_metrics': permuted_metrics
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL
            )
        os.replace(tmp_checkpoint, perm_checkpoint_file)

# --- 3. CALCULATE P-VALUES ---
# P-value = (Number of random iterations >= Observed result) / Total iterations
p_r2 = np.mean(np.array(permuted_metrics['r2']) >= observed_r2)
p_ccc = np.mean(np.array(permuted_metrics['ccc']) >= observed_ccc)
p_pearson = np.mean(np.array(permuted_metrics['pearson']) >= observed_pearson)
p_mae = np.mean(np.array(permuted_metrics['mae']) <= observed_mae) # Lower is better for MAE

'''
Observed R2: 0.1874 | p-value: 0.0016
Observed CCC: 0.4781 | p-value: 0.0019
Observed Pearson: 0.4987 | p-value: 0.0019
Observed MAE: 7.3414 | p-value: 0.0025

LOOCV Results for Best Model Configuration:
R2: 0.1874
CCC: 0.4782
Pearson: 0.4988
MAE: 7.3404

Generalizable model is essentially the same as the best model configuration
'''

print("\nPermutation Test Results:"
      f"\nObserved R2: {observed_r2:.4f} | p-value: {p_r2:.4f}"
      f"\nObserved CCC: {observed_ccc:.4f} | p-value: {p_ccc:.4f}"
      f"\nObserved Pearson: {observed_pearson:.4f} | p-value: {p_pearson:.4f}"
      f"\nObserved MAE: {observed_mae:.4f} | p-value: {p_mae:.4f}"
      )

print("LOOCV Results for Best Model Configuration:"
      f"\nR2: {sample_metrics['r2']:.4f}"
      f"\nCCC: {sample_metrics['ccc']:.4f}"
      f"\nPearson: {sample_metrics['pearson']:.4f}"
      f"\nMAE: {sample_metrics['mae']:.4f}"
      )

# --- 2. BOOTSTRAP CONFIGURATION ---
do_boot = False # Set to True to run the bootstrap for anatomical weights. This can be time-consuming, so only run if you need the weight significance table for the paper.

def extract_weights_from_pipeline(pipeline):
    regressor_step = pipeline.named_steps['regressor'].regressor_
    w_all = regressor_step.coef_
    
    prep = pipeline.named_steps['preprocessor']
    pca_transformer = prep.named_transformers_['brain_processing'].named_steps['pca']
    n_pcs = pca_transformer.n_components_
    V_boot = pca_transformer.components_
    
    w_pcs = w_all[:n_pcs]
    w_tracts = np.dot(w_pcs, V_boot)
    
    w_age = w_all[n_pcs]
    w_gender = w_all[n_pcs + 1]
    
    return np.concatenate([w_tracts, [w_age, w_gender]])

def extract_weights_from_pipeline(pipeline):
    regressor_step = pipeline.named_steps['regressor'].regressor_
    w_all = np.array(regressor_step.coef_).flatten()
    
    prep = pipeline.named_steps['preprocessor']
    pca_transformer = prep.named_transformers_['brain_processing'].named_steps['pca']
    n_pcs = pca_transformer.n_components_
    V_boot = pca_transformer.components_
    
    w_pcs = w_all[:n_pcs]
    w_tracts = np.dot(w_pcs, V_boot)
    
    w_age = w_all[n_pcs]
    w_gender = w_all[n_pcs + 1]
    
    return np.concatenate([w_tracts, [w_age, w_gender]])

if do_boot:
    np.random.seed(RANDOM_SEED)
    n_bootstrap = 10000
    bootstrapped_weights = []
    all_feature_names = brain_cols + ['DOB_age', 'Gender'] 

    print(f"Starting Bootstrap Significance Testing ({n_bootstrap} iterations)...")
    modal_pipe = clone(pipe_template)
    modal_pipe.set_params(**best_modal_params)
    modal_pipe.fit(X_full, y)
    w_observed = extract_weights_from_pipeline(modal_pipe)

    for i in tqdm(range(n_bootstrap)):
        # Resample data with replacement
        X_res, y_res = resample(X_full, y, random_state=i)
        
        # Clone and fit the pipeline
        boot_model = clone(pipe_template)
        boot_model.set_params(**best_modal_params)
        boot_model.fit(X_res, y_res)
        
        # Extract weights
        iteration_weights = extract_weights_from_pipeline(boot_model)
        bootstrapped_weights.append(iteration_weights)

    # --- 3. CALCULATE STATISTICS ---
    bootstrapped_weights = np.array(bootstrapped_weights)
    summary_stats = []

    for idx, name in enumerate(all_feature_names):
        w_dist = bootstrapped_weights[:, idx]
        w_magnitude_dist = np.abs(w_dist)

        beta = w_observed[idx]
        abs_beta = np.abs(beta)
        mean_beta = np.mean(w_dist)
        mean_absolute_beta = np.mean(w_magnitude_dist)

        lower_ci = np.percentile(w_dist, 2.5)  # 95% CI Lower
        upper_ci = np.percentile(w_dist, 97.5) # 95% CI Upper

        abs_lower_ci = np.percentile(w_magnitude_dist, 2.5)
        abs_upper_ci = np.percentile(w_magnitude_dist, 97.5)
        
        # Significance: Interval does not cross zero
        is_sig = not (lower_ci <= 0 <= upper_ci)
        is_sig_abs = abs_lower_ci > 0  # For absolute magnitude significance
        
        summary_stats.append({
            'Feature': name,
            'Beta': beta,
            'Abs_Beta': abs_beta,
            'Mean_Beta': mean_beta,
            'Mean_Absolute_Beta': mean_absolute_beta,
            '95%_CI_Lower': lower_ci,
            '95%_CI_Upper': upper_ci,
            'SD': np.std(w_dist),
            'Significant': is_sig,
            'Abs_95%_CI_Lower': abs_lower_ci,
            'Abs_95%_CI_Upper': abs_upper_ci,
            'Abs_SD': np.std(w_magnitude_dist),
            'Abs_Significant': is_sig_abs
        })

    # --- 4. FINAL RESULTS TABLE ---
    weight_results_df = pd.DataFrame(summary_stats)
    weight_results_df = weight_results_df.sort_values(by='Abs_Beta', ascending=False)

    # Save to CSV for your manuscript figures
    weight_results_df.to_csv("bootstrapped_anatomical_weights.csv", index=False)

    print("\nTop 10 Significant Predictors:")
    print(weight_results_df[weight_results_df['Significant'] == True].head(10))

# --- 5. BOOTSTRAPPED PERMUTATION ABLATION (WITH CONFIDENCE INTERVALS) ---
# TARGET_PERMUTATIONS = 1000  # Change this to 10000 when you want to expand the arrays later

# ablation_checkpoint_file = f"ablation_CIs_checkpoint_ccc_{strategy}.pkl"
# ablation_results_dict = {}  # Changed to dict for easy updating: {feature_name: result_dict}
# completed_features_legacy = set()
# raw_drops_dict = {}  # Stores the actual array of drops: {feature_name: [drop1, drop2, ...]}
# all_feature_names = brain_cols + ['DOB_age', 'Gender'] 

# # 1. Load Checkpoint if it exists
# if os.path.exists(ablation_checkpoint_file):
#     try:
#         with open(ablation_checkpoint_file, 'rb') as f:
#             checkpoint = pickle.load(f)
            
#             # Handle legacy list format or new dict format for ablation_results
#             res = checkpoint.get('ablation_results', [])
#             if isinstance(res, list):
#                 ablation_results_dict = {item['Feature']: item for item in res}
#             else:
#                 ablation_results_dict = res
                
#             completed_features_legacy = checkpoint.get('completed_features', set())
#             raw_drops_dict = checkpoint.get('raw_drops', {})
            
#         print(f"Loaded Checkpoint. Found {len(ablation_results_dict)} completed or partially completed features.")
#     except Exception as e:
#         print(f"Could not load ablation checkpoint. Starting from scratch. Error: {e}")

# # 2. Determine exactly which features need more permutations
# features_to_run = []
# for feature in all_feature_names:
#     # Legacy handling: If it was completed in the old code, it ran 10,000 times
#     if feature in completed_features_legacy and feature not in raw_drops_dict:
#         perms_done = 10000 
#     else:
#         perms_done = len(raw_drops_dict.get(feature, []))
        
#     if perms_done < TARGET_PERMUTATIONS:
#         features_to_run.append((feature, perms_done))

# # Only run the heavy pre-fitting and loop if there are features left to process
# if len(features_to_run) > 0:
#     print(f"\nPre-fitting 45 LOOCV models for rapid permutation ablation on {len(features_to_run)} features...")
    
#     loocv_models = []
#     loo = LeaveOneOut()
#     y_pred_baseline = np.zeros_like(y, dtype=float)

#     for train_idx, test_idx in loo.split(X_full):
#         X_train, y_train = X_full[train_idx], y[train_idx]
        
#         pipe = clone(modal_pipe)
#         pipe.fit(X_train, y_train)
        
#         loocv_models.append((test_idx[0], pipe))
#         y_pred_baseline[test_idx[0]] = pipe.predict(X_full[test_idx].reshape(1, -1))[0]

#     baseline_r2_ablation = r2_score(y, y_pred_baseline)
#     baseline_ccc_ablation = concordance_correlation_coefficient(y, y_pred_baseline)
#     print(f"Verified Baseline LOOCV R2: {baseline_r2_ablation:.4f}")
#     print(f"Verified Baseline LOOCV CCC: {baseline_ccc_ablation:.4f}")

#     rng = np.random.default_rng(seed=RANDOM_SEED)

#     for feature, perms_done in tqdm(features_to_run, desc="Processing Features"):
#         perms_needed = TARGET_PERMUTATIONS - perms_done
        
#         # Determine exact column indices
#         cols_to_shuffle = []
#         if feature in brain_cols:
#             cols_to_shuffle.append(brain_cols.index(feature))
#         else:
#             cols_to_shuffle.append(n_brain + protected_vars.index(feature))
#             cols_to_shuffle.append(n_brain + len(protected_vars) + confound_vars.index(feature))
            
#         # Get existing drops (if resuming a feature midway)
#         feature_r2_drops = raw_drops_dict.get(feature, [])
#         feature_ccc_drops = raw_drops_dict.get(feature, [])
        
#         # Inner Permutation Loop (Only running the missing number of perms)
#         for p in trange(perms_needed, leave=False, desc=f"{feature} ({perms_done} -> {TARGET_PERMUTATIONS})"):
#             X_perm = X_full.copy()
            
#             for col_idx in cols_to_shuffle:
#                 X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
                
#             y_pred_perm = np.zeros_like(y, dtype=float)
#             for test_idx, pipe in loocv_models:
#                 y_pred_perm[test_idx] = pipe.predict(X_perm[test_idx].reshape(1, -1))[0]
                
#             #ablated_r2 = r2_score(y, y_pred_perm)
#             #feature_r2_drops.append(baseline_r2_ablation - ablated_r2)
#             ablated_ccc = concordance_correlation_coefficient(y, y_pred_perm)
#             feature_ccc_drops.append(baseline_ccc_ablation - ablated_ccc)
            
#         # Update raw drops dict
#         raw_drops_dict[feature] = feature_ccc_drops
            
#         # Calculate CIs using all aggregated drops for this feature
#         drops_array = np.array(feature_ccc_drops)
#         mean_drop = np.mean(drops_array)
#         ci_lower = np.percentile(drops_array, 2.5)
#         ci_upper = np.percentile(drops_array, 97.5)
#         is_significant = (ci_lower > 0)
        
#         ablation_results_dict[feature] = {
#             'Feature': feature,
#             'Mean_CCC_Drop': mean_drop,
#             '95%_CI_Lower': ci_lower,
#             '95%_CI_Upper': ci_upper,
#             'Proportion_Variance_Lost_%': (mean_drop / baseline_ccc_ablation) * 100 if baseline_ccc_ablation > 0 else 0,
#             'Significant_Drop': is_significant,
#             'Permutations_Run': len(drops_array) # Metadata to track array size
#         }
        
#         # 4. Safe Pickle Save (Saves dicts and raw arrays)
#         tmp_checkpoint = ablation_checkpoint_file + ".tmp"
#         with open(tmp_checkpoint, 'wb') as f:
#             pickle.dump({
#                 'ablation_results': ablation_results_dict,
#                 'completed_features': completed_features_legacy, # Preserved for backward compatibility
#                 'raw_drops': raw_drops_dict
#             }, f, protocol=pickle.HIGHEST_PROTOCOL)
#         os.replace(tmp_checkpoint, ablation_checkpoint_file)

# # --- 6. FORMAT AND SAVE FINAL ABLATION RESULTS ---
# # Convert dict to flat DataFrame
# ablation_df = pd.DataFrame(list(ablation_results_dict.values()))
# ablation_df = ablation_df.sort_values(by="Mean_CCC_Drop", ascending=False)
# ablation_df.to_csv(f"feature_ablation_permutation_CIs_{strategy}_CCC.csv", index=False)

# print("\nTop 10 Features by CCC Drop (with 95% CIs):")
# print(ablation_df[['Feature', 'Mean_CCC_Drop', '95%_CI_Lower', '95%_CI_Upper', 'Significant_Drop', 'Permutations_Run']].head(10).to_string(index=False))