import os
import pandas as pd
import numpy as np
import pickle

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)

# # read the excel table1
# df = pd.read_excel('table2.xlsx')
# cols = ['Median_Strength', 'PC1', 'Entropy', 'ARI']
# # For the cols, keep three decimal places, and put the CI (col_name + '_CI') in parentheses, with three decimal places
# for col in cols:
#     df[col] = df[col].apply(lambda x: f"{x:.3f}")
#     x = df[col + '_CI'].iloc[0]
#     # Identify the two numbers in the CI string (seperated by at least one or more spaces)
#     df[col + '_CI'] = df[col + '_CI'].apply(lambda x: x.replace('[', '').replace(']', ''))
#     df[col + '_CI'] = df[col + '_CI'].apply(lambda x: [float(i) for i in x.split()])
#     df[col + '_CI'] = df[col + '_CI'].apply(lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]")
#     df[col] = df[col] + ' ' + df[col + '_CI']
#     df = df.drop(columns=[col + '_CI'])

# print(df.to_csv('table2_combined.csv', index=False))

df = pd.read_csv('group_pairwise_comparisons_10000_10000.csv')
cis = {
    'Observed_Strength_Diff': ('CI_Strength_Diff', 'p_adj_Strength_Diff'),
    'Observed_Pc1_Diff': ('CI_Pc1_Diff', 'p_adj_Pc1_Diff'),
    'Observed_Entropy_Diff': ('CI_Entropy_Diff', 'p_adj_Entropy_Diff'),
    #'Observed_Frobenius': ('CI_Frobenius', 'p_adj_Frobenius')

}

print(df.columns)
def stars(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return ''

cols = list(cis.keys())
col_names = ['Metric', 'Comparison']
for key in cols:
    ci_col, p_col = cis[key]
    df[key] = df[key].apply(lambda x: f"{x:.3f}")
    df[ci_col] = df[ci_col].apply(lambda x: [float(i) for i in x.replace('[', '').replace(']', '').split()])
    df[ci_col] = df[ci_col].apply(lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]")
    #df[key] = df[key] + ' ' + df[ci_col]
    df[p_col] = df[p_col].apply(lambda x: f"{x:.3f}{stars(float(x))}")
    df = df.drop(columns=[ci_col])
    col_names.append(key)
    col_names.append(p_col)

# metrics should go in FA, MD, RD, AD order
# Comparisons should go 33 vs 36; 36 vs 39; 33 vs 39
metric_order = ['FA', 'MD', 'RD', 'AD']
comparison_order = ['33 vs 36', '36 vs 39', '33 vs 39']
df['Metric'] = pd.Categorical(df['Metric'], categories=metric_order, ordered=True)
df['Comparison'] = pd.Categorical(df['Comparison'], categories=comparison_order, ordered=True)
df = df.sort_values(by=['Metric', 'Comparison'])

def rename_deltas(k):
    k_new = k.replace('Observed_', 'Δ')
    k_new = k_new.replace('Diff', '')
    k_new = k_new.replace('_', ' ')
    k_new = k_new.replace('Pc1', 'PC1')
    k_new = k_new.replace('Frobenius', 'Frobenius Norm')
    return k_new

def rename_p(k):
    k_new = k.replace('p_adj_', 'p-adj ')
    k_new = k_new.replace('Diff', '')
    return k_new

for key in cols:
    new_name = rename_deltas(key)
    df.rename(columns={key: new_name}, inplace=True)
    col_names[col_names.index(key)] = new_name

    new_name = rename_p(cis[key][1])
    df.rename(columns={cis[key][1]: new_name}, inplace=True)
    col_names[col_names.index(cis[key][1])] = new_name

df[col_names].to_excel('table3_combined.xlsx', index=False)