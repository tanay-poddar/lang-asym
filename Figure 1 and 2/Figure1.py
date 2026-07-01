import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from matplotlib.ticker import LinearLocator
from scipy.stats import linregress

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 25

def star(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''
    
def outlier_removal(x, y):
    q3, q1 = np.percentile(y, [75, 25])
    iqr = q3 - q1
    booly = np.logical_or(np.asanyarray(y) < q1 - 1.5*iqr, np.asanyarray(y) > q3 + 1.5*iqr)
    x_nooutliers = np.asanyarray(x)[~booly]
    y_nooutliers = np.asanyarray(y)[~booly]
    return x_nooutliers, y_nooutliers, booly

data = r"C:\Users\tanay\OneDrive\Desktop\Huang\Asymmetry Project\All Data\Asymmetry All DataFrame.xlsx"
df = pd.read_excel(data, sheet_name='Sheet1')
df = df[~(df["BabyID"].str.contains("_", na=False))]

TRACTS = ['SLF', 'EC', 'IFO', 'UNC', 'CC', 'TAP']
METRICS = ['FA', 'MD', 'RD', 'AD']


y_labels = {
    'FA': 'FA',
    'MD': 'MD $(x10^-3 mm^2/s)$',
    'AD': 'AD $(x10^-3 mm^2/s)$',
    'RD': 'RD $(x10^-3 mm^2/s)$'
}


# Create a figure with metrics as rows and tracts as columns, with shared x-axis
fig, axes = plt.subplots(nrows=len(METRICS), ncols=len(TRACTS), figsize=(4*len(TRACTS)+4,16), sharex=True)

p_val_df = pd.DataFrame(columns=['Metric', 'Tract', 'Side', 'r_value', 'p_value'])

for i, metric in enumerate(METRICS):
    for j, tract in enumerate(TRACTS):
        ax = axes[i, j]
        age, left, right = df['GA scan'], df[f'{metric}_{tract}_L'], df[f'{metric}_{tract}_R']
    
        if metric != 'FA':
            left *= 1e3
            right *= 1e3

        left_age_nooutliers, left_no_outliers, bool_left = outlier_removal(age, left)
        right_age_nooutliers, right_no_outliers, bool_right = outlier_removal(age, right)
        sns.scatterplot(x=left_age_nooutliers, y=left_no_outliers, ax=ax, color='red', marker='o', alpha=0.25, s=25)
        sns.scatterplot(x=right_age_nooutliers, y=right_no_outliers, ax=ax, color='blue', marker='X', alpha=0.25, s=25)
        _, _, r_value_left, p_value_left, _ = linregress(age, left)
        left_reg = sns.regplot(
            x=age, y=left, scatter=False, ax=ax, color='red',
            marker='o', line_kws={'linewidth': 3.5}
        )
        if p_value_left > 0.05 and left_reg.collections:
            left_reg.collections[-1].set_facecolor('gray')
            left_reg.collections[-1].set_alpha(0.2)
        if ax.lines:
            ax.lines[-1].set_alpha(0.5 if p_value_left > 0.05 else 1.0)

        _, _, r_value_right, p_value_right, _ = linregress(age, right)
        right_reg = sns.regplot(
            x=age, y=right, scatter=False, ax=ax, color='blue',
            marker='X', line_kws={'linewidth': 3.5}
        )
        if p_value_right > 0.05 and right_reg.collections:
            right_reg.collections[-1].set_facecolor('gray')
            right_reg.collections[-1].set_alpha(0.2)
        if ax.lines:
            ax.lines[-1].set_alpha(0.5 if p_value_right > 0.05 else 1.0)

        p_val_df.loc[len(p_val_df)] = [metric, tract, 'Left', r_value_left, p_value_left]
        p_val_df.loc[len(p_val_df)] = [metric, tract, 'Right', r_value_right, p_value_right]

        ax.set_title(tract if (i== 0) else "", fontsize=25)
        ax.set_xlabel("PMW (weeks)" if (i == len(METRICS) - 1) else "", fontsize=25)
        ax.set_ylabel(y_labels[metric] if j==0 else "", fontsize=25)

        ax.spines[['top','bottom','left','right']].set_linewidth(2)
        ax.spines[['top', 'right']].set_color('none')
        ax.spines[['bottom', 'left']].set_color('black')
        ax.tick_params(axis='both', colors='black', width=3)
        ax.tick_params(axis='both', which='major', labelsize=25)
        ax.set_xticks([33, 36, 39])
        ax.yaxis.set_major_locator(LinearLocator(4))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.2f}'))


# Apply multiple comparison correction to the p-values
from statsmodels.stats.multitest import multipletests
p_val_df['p_value_corrected'] = multipletests(p_val_df['p_value'], method='fdr_bh')[1]

for index, row in p_val_df.iterrows():
    padj = row['p_value_corrected']
    if padj < 0.001:
        p_value_str = f"p<0.001***"
    else:
        p_value_str = f"p={padj:.3f}{star(padj)}"
    print(f"{row['Metric']} {row['Tract']} {row['Side']}:\nr={row['r_value']:.3f},\n{p_value_str}")

plt.tight_layout()
os.chdir(os.path.dirname(__file__))
plt.savefig("Figure 1.png", dpi=600)
print("Figure 1 Complete")
plt.savefig("Figure 1.svg", dpi=600)


