import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from matplotlib.ticker import LinearLocator
from scipy.stats import linregress, t
from statsmodels.stats.multitest import multipletests
import matplotlib.gridspec as gridspec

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

def color_function(metric, slope):
    if metric == 'FA':
        return 'red' if slope > 0 else 'blue'
    else:
        return 'red' if slope < 0 else 'blue'

data = r"C:\Users\tanay\OneDrive\Desktop\Huang\Asymmetry Project\All Data\Asymmetry All DataFrame.xlsx"
df = pd.read_excel(data, sheet_name='Sheet1')
df = df[~(df["BabyID"].str.contains("_", na=False))]

TRACTS = ['SLF', 'EC', 'IFO', 'UNC', 'CC', 'TAP']
METRICS = ['FA', 'MD', 'RD', 'AD']
results = []

# Pre-calculate to determine significance
for metric in METRICS:
    for tract in TRACTS:
        age = df['GA scan']
        asym = df[f'{metric}_{tract}_ASYM'] * 1e2
        res = linregress(age, asym)
        results.append({
            'Metric': metric, 'Tract': tract, 
            'r': res.rvalue, 'p': res.pvalue, 'slope': res.slope, 'stderr': res.stderr
        })

res_df = pd.DataFrame(results)
res_df['p_adj'] = multipletests(res_df['p'], method='fdr_bh')[1]
res_df['significant'] = res_df['p_adj'] < 0.05

# --- Plotting with GridSpec ---
fig = plt.figure(figsize=(32, 16), layout='tight')
master_gs = gridspec.GridSpec(1, 2, width_ratios=[2.25, 1], wspace=0.4)
gs_left = gridspec.GridSpecFromSubplotSpec(len(METRICS), 1, subplot_spec=master_gs[0], hspace=0.4)

y_labels = {
    'FA': '$FA_{ASYM} (x10^{-2})$',
    'MD': '$MD_{ASYM} (x10^{-2})$',
    'AD': '$AD_{ASYM} (x10^{-2})$',
    'RD': '$RD_{ASYM} (x10^{-2})$'
}

for i, metric in enumerate(METRICS):
    sig_tracts = res_df[(res_df['Metric'] == metric) & (res_df['significant'])]
    num_sig = len(sig_tracts)
    # if num_sig > 0:
    #     left_space = (len(TRACTS) - num_sig) / 2
    #     right_space = (len(TRACTS) - num_sig) / 2
        
    #     if left_space > 0:
    #         row_outer_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_left[i], width_ratios=[left_space, num_sig, right_space], wspace=0)
    #         inner_spec = row_outer_gs[1]
    #     else:
    #         inner_spec = gs_left[i]

    #     row_gs = gridspec.GridSpecFromSubplotSpec(1, num_sig, subplot_spec=inner_spec, wspace=0.1)
    if num_sig > 0:
        # Use a smaller denominator to let the plots expand horizontally
        # Setting this to 4 or 5 instead of 6 (len(TRACTS)) makes each plot wider
        active_slots = 4 
        
        left_space = (active_slots - num_sig) / 2
        right_space = (active_slots - num_sig) / 2
        
        if left_space > 0:
            # width_ratios here controls how much 'meat' the plots have vs the empty sides
            row_outer_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_left[i], 
                                                            width_ratios=[left_space, num_sig, right_space], 
                                                            wspace=0)
            inner_spec = row_outer_gs[1]
        else:
            inner_spec = gs_left[i]

        # Increase wspace here to give individual plots breathing room so they don't look crowded
        row_gs = gridspec.GridSpecFromSubplotSpec(1, num_sig, subplot_spec=inner_spec, wspace=0.35)    
        for j, (_, row_data) in enumerate(sig_tracts.iterrows()):
            ax = fig.add_subplot(row_gs[j])
            tract = row_data['Tract']
            
            # Plotting Logic
            y_data = df[f'{metric}_{tract}_ASYM'] * 1e2
            x_data = df['GA scan']

            x_out, y_out, bool_out = outlier_removal(x_data, y_data)
            sns.scatterplot(x=x_out, y=y_out, color='grey', alpha=0.25, s=25)
            sns.regplot(x=x_data, y=y_data, ax=ax, scatter=False,
                        line_kws={'color':color_function(metric, row_data['slope']), 'linewidth':3.5})
            
            # Formatting
            ax.set_title(f"{tract}", fontsize=25)
            ax.set_xticks([33, 36, 39])
            ax.set_xlabel("Age (PMW)" if i == len(METRICS)-1 else "", fontsize=25)
            ax.set_ylabel(f"{y_labels[metric]}" if j == 0 else "", fontsize=25)

            ax.spines[['top','bottom','left','right']].set_linewidth(2)
            ax.spines[['top', 'right']].set_color('none')
            ax.spines[['bottom', 'left']].set_color('black')
            ax.tick_params(axis='both', colors='black', width=3)
            ax.tick_params(axis='both', which='major', labelsize=25)
            ax.set_xticks([33, 36, 39])
            ax.yaxis.set_major_locator(LinearLocator(4))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.2f}'))
            
            # # Stats Text
            stats_text = f"\nr={row_data['r']:.3f}\np={row_data['p_adj']:.3f}{star(row_data['p_adj'])}"
            print(f"{metric} {tract}: {stats_text}")
            # ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, verticalalignment='top', fontsize=12)
gs_right = gridspec.GridSpecFromSubplotSpec(len(METRICS), 1, subplot_spec=master_gs[1], hspace=0.4)

for i, metric in enumerate(METRICS):
    ax_bar = fig.add_subplot(gs_right[i])
    metric_data = res_df[res_df['Metric'] == metric]
    
    # Determine colors based on lateralization (slope direction)
    colors = []
    for _, r in metric_data.iterrows():
        if not r['significant']: colors.append('gray')
        else: colors.append(color_function(metric, r['slope']))
    
    metric_data['ci'] = metric_data['stderr'] * t.ppf(1 - 0.05/2, df=len(df) - 2)
    ax_bar.bar(metric_data['Tract'], metric_data['slope'] * 1e2, yerr=metric_data['ci'] * 1e2, color=colors, capsize=5)
    ax_bar.set_title(f"${metric}_{{ASYM}}$ Linear Slopes")
    ax_bar.set_ylabel("Slope (x$10^{-2}$)")
    ax_bar.axhline(0, color='black', lw=1)
    ax_bar.yaxis.set_major_locator(LinearLocator(4))
    ax_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.2f}'))

os.chdir(os.path.dirname(__file__))
plt.savefig("Figure 2.png", dpi=600)
print("Figure 2 Complete")
plt.savefig("Figure 2.svg", dpi=600)


