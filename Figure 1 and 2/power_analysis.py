import numpy as np
import pandas as pd
from statsmodels.stats.power import FTestAnovaPower

np.random.seed(42)  # For reproducibility

# 1. Define your data
data = r"C:\Users\tanay\OneDrive\Desktop\Huang\Asymmetry Project\All Data\Asymmetry All DataFrame.xlsx"
df = pd.read_excel(data, sheet_name='Sheet1')
df = df[~(df["BabyID"].str.contains("_", na=False))]

METRICS = ['FA', 'MD', 'RD', 'AD']
TRACTS = ['SLF', 'EC', 'IFO', 'UNC', 'CC', 'TAP']
N_BOOTSTRAPS = 1000

analysis = FTestAnovaPower()
power_results = []

for metric in METRICS:
    tract_cols = [f'{metric}_{tract}_{direction}' for tract in TRACTS for direction in ['L', 'R']]
    temp_df = df[tract_cols + ['Template']].copy()
    temp_df[f'Global_{metric}'] = temp_df[tract_cols].mean(axis=1, skipna=True)
    temp_df = temp_df.dropna(subset=[f'Global_{metric}', 'Template'])
    
    k_groups = temp_df['Template'].nunique()
    if k_groups < 2:
        continue
        
    col_name = f'Global_{metric}'
    boot_cohen_f = []
    
    # Step 1: Bootstrap to estimate a stable Cohen's f
    for i in range(N_BOOTSTRAPS):
        # Sample with replacement within each group to maintain the 17:32:32 ratio
        boot_df = temp_df.groupby('Template').sample(frac=1, replace=True)
        
        group_stats = boot_df.groupby('Template')[col_name].agg(['mean', 'count', 'var'])
        df_total = group_stats['count'].sum() - k_groups
        
        # Skip invalid samples (e.g., zero variance)
        if df_total <= 0 or group_stats['var'].sum() == 0:
            continue
            
        pooled_var = np.sum((group_stats['count'] - 1) * group_stats['var']) / df_total
        pooled_std = np.sqrt(pooled_var)
        
        group_means = group_stats['mean'].values
        mean_gen = np.mean(group_means) 
        std_of_means = np.sqrt(np.sum((group_means - mean_gen)**2) / k_groups)
        
        cohen_f = std_of_means / pooled_std
        if cohen_f > 0:
            boot_cohen_f.append(cohen_f)
            
    # Step 2: Plug the bootstrapped estimate into the power calculation
    if boot_cohen_f:
        # Use the median for the most robust point estimate
        median_f = np.median(boot_cohen_f)
        
        # Optional: Calculate CI to see how wide the spread is
        lower_f = np.percentile(boot_cohen_f, 2.5)
        upper_f = np.percentile(boot_cohen_f, 97.5)
        
        # Calculate Required N using the bootstrapped effect size
        req_n = analysis.solve_power(effect_size=median_f, alpha=0.05, power=0.95, k_groups=k_groups)
        
        power_results.append({
            'Metric': f'Global {metric}',
            'Bootstrapped_Cohen_f': round(median_f, 3),
            '95%_CI_Cohen_f': f"[{round(lower_f, 3)} - {round(upper_f, 3)}]",
            'Required_Total_N': int(np.ceil(req_n)),
            'Required_Per_Group': int(np.ceil(req_n / k_groups))
        })

power_df = pd.DataFrame(power_results)
print(power_df)