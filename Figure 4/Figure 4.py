import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import pearsonr, norm

# ──────────────────────────────────────────────────────────────
# 0. DYNAMIC FONT SIZES & CONFIGURATION
# ──────────────────────────────────────────────────────────────
GLOBAL_BASE_FONT_SIZE = 20
TITLE_FONT_SIZE       = 32
AXIS_LABEL_FONT_SIZE  = 30
TICK_LABEL_FONT_SIZE  = 28
LEGEND_FONT_SIZE      = 28
ANNOTATION_FONT_SIZE  = 24  
POLAR_LABEL_FONT_SIZE = 28  
POLAR_PCT_FONT_SIZE   = 24  
LOLLIPOP_TEXT_SIZE    = 24  

# INCREASED FIGURE HEIGHT to allow the circle to grow
FIG_SIZE = (24, 20)
FIG_DPI  = 600

# ──────────────────────────────────────────────────────────────
# 1. SETUP & HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────
def concordance_correlation_coefficient(y_true, y_pred):
    cor = np.corrcoef(y_true, y_pred)[0, 1]
    mean_true, mean_pred = np.mean(y_true), np.mean(y_pred)
    var_true, var_pred = np.var(y_true), np.var(y_pred)
    sd_true, sd_pred = np.std(y_true), np.std(y_pred)
    numerator = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred)**2
    return numerator / denominator

def safe_parse_list(val):
    if pd.isna(val): return []
    try:
        clean_val = str(val).strip().strip('"').strip("'")
        return ast.literal_eval(clean_val)
    except (ValueError, SyntaxError):
        try:
            return [int(i.strip()) for i in str(val).replace('[','').replace(']','').split(',') if i.strip()]
        except:
            return []

# Change directory to current file's directory for consistent file access
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ──────────────────────────────────────────────────────────────
# 2. LOAD ALL DATA
# ──────────────────────────────────────────────────────────────
df_res = pd.read_csv("nested_results_detailed_asym.csv")
df_bootstrap = pd.read_csv("bootstrapped_anatomical_weights.csv")

df_bootstrap['Importance'] = (df_bootstrap['Abs_Beta'].abs() / df_bootstrap['Abs_Beta'].abs().sum()) * 100
df_bootstrap['SNR'] = df_bootstrap['Abs_Beta'].abs() / (df_bootstrap['SD'])

# Group by 'Tract' to find the Importance of tracts and covariates
df_bootstrap['Tract'] = df_bootstrap['Feature'].apply(lambda x: x.split('_')[1] if '_' in x else 'Covariates')
df_bootstrap['Metric'] = df_bootstrap['Feature'].apply(lambda x: x.split('_')[0] if '_' in x else 'Covariates')
df_bootstrap['Tract'] = df_bootstrap['Tract'].apply(lambda x: 'Covariates' if 'age' in x else x)
df_bootstrap['Metric'] = df_bootstrap['Metric'].apply(lambda x: 'Covariates' if 'age' in x else x)

# Print the importance of each tract and covariate for verification
tract_importance = df_bootstrap.groupby('Tract')['Importance'].sum().sort_values(ascending=False)
print("Importance of each tract and covariate:")
print(tract_importance)

# Print the importance of each metric and covariate for verification

metric_importance = df_bootstrap.groupby('Metric')['Importance'].sum().sort_values(ascending=False)
print("Importance of each metric and covariate:")
print(metric_importance)

# print the importance of each covariate for verification
print("\nImportance of each covariate:")
covariate_importance = df_bootstrap[df_bootstrap['Tract'] == 'Covariates']['Importance'].sort_values(ascending=False)
print(covariate_importance)



# ──────────────────────────────────────────────────────────────
# 3. SETUP FIGURE & GRIDSPEC
# ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi':       FIG_DPI,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'font.family':      'Arial',
    'font.size':        GLOBAL_BASE_FONT_SIZE,
})

fig = plt.figure(figsize=FIG_SIZE)

# CHANGED: Added a 3rd column specifically for the legend.
# width_ratios: [1 (Scatter), 2.5 (Polar), 0.6 (Legend)]
gs = plt.GridSpec(2, 3, width_ratios=[2, 3, 0.1], height_ratios=[2.2, 1.0], hspace=0, wspace=0.1)

ax1 = fig.add_subplot(gs[0, 0])                      
ax2 = fig.add_subplot(gs[0, 1], projection='polar')  
ax_leg = fig.add_subplot(gs[0, 2]) # NEW AXIS FOR LEGEND
ax_leg.axis('off')                 # Hide axes for the legend box
ax3 = fig.add_subplot(gs[1, :])                      

# ──────────────────────────────────────────────────────────────
# PLOT 1: Live Performance
# ──────────────────────────────────────────────────────────────
if len(df_res) > 1:
    actual = df_res['Actual']
    pred = df_res['Predicted']
    
    r2 = r2_score(actual, pred)
    mae = mean_absolute_error(actual, pred)
    ccc = concordance_correlation_coefficient(actual, pred)
    r_corr, p_val = pearsonr(actual, pred)
    
    sns.regplot(x=actual, y=pred, line_kws={'color':'black', 'lw': 2}, ax=ax1, scatter_kws={'s': 400})
    
    min_val = min(actual.min(), pred.min()) - 5
    max_val = max(actual.max(), pred.max()) + 5
    ax1.set_xlim(min_val, max_val)
    ax1.set_ylim(min_val, max_val)
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_anchor('N')
    
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_axisbelow(True)
    
    ax1.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    ax1.set_title(f"Model Prediction", fontsize=TITLE_FONT_SIZE, pad=15)
    ax1.set_xlabel("Actual Language Score", fontsize=AXIS_LABEL_FONT_SIZE)
    ax1.set_ylabel("Predicted Language Score", fontsize=AXIS_LABEL_FONT_SIZE)
    ax1.set_xticks([60, 70, 80, 90, 100, 110])
    ax1.set_yticks([60, 70, 80, 90, 100, 110])

# ──────────────────────────────────────────────────────────────
# PLOT 2: Radial Importance Chart
# ──────────────────────────────────────────────────────────────
cov_cols = ['Gender', 'DOB_age']
df_cov   = df_bootstrap[df_bootstrap['Feature'].isin(cov_cols)].copy()
df_feat  = df_bootstrap[~df_bootstrap['Feature'].isin(cov_cols)].copy()

df_feat['Tract']  = df_feat['Feature'].apply(lambda x: x.split('_')[1] if '_' in x else x)
df_feat['Metric'] = df_feat['Feature'].apply(lambda x: x.split('_')[0] if '_' in x else x)

colors = {
    "FA": plt.get_cmap('OrRd')(0.7),
    "MD": plt.get_cmap('PuBu')(0.7),
    "RD": plt.get_cmap('RdPu')(0.7),
    "AD": plt.get_cmap('YlGn')(0.7),
    "Gender": "#4A5568", 
    "DOB_age": "#9BAAB8",
}

metric_stack_order = ["AD", "RD", "MD", "FA"]
cov_stack_order = ["Gender", "DOB_age"]

tract_total = df_feat.groupby('Tract')['Importance'].sum()
cov_total   = df_cov['Importance'].sum()
all_totals = tract_total.copy()
all_totals['Covariates'] = cov_total
all_totals = all_totals.sort_values(ascending=False)
sorted_items = all_totals.index.tolist()

inner_r = 0.30; max_r = 1.00; radial_range = max_r - inner_r; axis_max = 40  
def imp_to_height(imp): return (imp / axis_max) * radial_range

n_items = len(sorted_items); n_sectors = n_items + 1
sector = 2 * np.pi / n_sectors; bar_width = sector * (1 - 0.08)
theta_spoke = 0.0
thetas = [(i + 1) * sector for i in range(n_items)]

ax2.set_theta_zero_location('N')
ax2.set_theta_direction(1)

for ti, item in enumerate(sorted_items):
    angle = thetas[ti]; bottom = inner_r; total_height = 0
    
    if item == 'Covariates':
        for cov in cov_stack_order:
            imp = df_cov.loc[df_cov['Feature'] == cov, 'Importance'].sum()
            height = imp_to_height(imp)
            if height > 0:
                ax2.bar(angle, height, width=bar_width, bottom=bottom, color=colors[cov], linewidth=0.5, edgecolor='white', align='center', zorder=2)
                bottom += height; total_height += height
    else:
        for metric in metric_stack_order:
            val_df = df_feat[(df_feat['Tract'] == item) & (df_feat['Metric'] == metric)]
            imp = val_df['Importance'].sum() if not val_df.empty else 0
            height = imp_to_height(imp)
            if height > 0:
                ax2.bar(angle, height, width=bar_width, bottom=bottom, color=colors[metric], linewidth=0.5, edgecolor='white', align='center', zorder=2)
                bottom += height; total_height += height

    label_radius = inner_r + total_height + (0.15 * radial_range)
    label_text = "Cov" if item == 'Covariates' else item
    ax2.text(angle, label_radius, label_text, fontsize=POLAR_LABEL_FONT_SIZE, ha='center', va='center', color='#111111', fontweight='500')

pct_ticks = [0, 10, 20, 30, 40]
t_full = np.linspace(0, 2 * np.pi, 360)
cov_idx = sorted_items.index('Covariates')
cov_angle = thetas[cov_idx]
ring_end_angle = cov_angle - (bar_width / 2)
t_partial = np.linspace(0, ring_end_angle, 200)

for pct in pct_ticks:
    r = inner_r + (pct / axis_max) * radial_range
    if pct <= 10: ax2.plot(t_full, [r] * 360, color='#cccccc', lw=0.6, linestyle='--', zorder=1)
    else: ax2.plot(t_partial, [r] * len(t_partial), color='#cccccc', lw=0.6, linestyle='--', zorder=1)
    ax2.plot([theta_spoke - 0.025, theta_spoke + 0.025], [r, r], color='#555555', lw=1.2, zorder=4)
    ax2.text(theta_spoke + 0.08, r, f'{pct}%', fontsize=POLAR_PCT_FONT_SIZE, color='#333333', ha='center', va='center', zorder=5, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))

ax2.plot([theta_spoke, theta_spoke], [inner_r - 0.01, inner_r + radial_range], color='#888888', lw=1.0, zorder=3)
ax2.set_xticks([]); ax2.set_yticks([])
ax2.spines['polar'].set_visible(False)

max_imp = all_totals.max()
max_bar_r = inner_r + imp_to_height(max_imp)
ax2.set_ylim(0, max(max_r, max_bar_r) + 0.05)  
ax2.set_title("Feature Importance", fontsize=TITLE_FONT_SIZE, pad=15)
ax2.set_anchor('N')

# ──────────────────────────────────────────────────────────────
# LEGEND AXIS (ax_leg)
# ──────────────────────────────────────────────────────────────
legend_items = [mpatches.Patch(color=colors[m], label=f'{m} ASYM') for m in ["FA", "MD", "RD", "AD"]] + [
    mpatches.Patch(color=colors["DOB_age"], label="Age (covariate)"),
    mpatches.Patch(color=colors["Gender"],  label="Gender (covariate)"),
]

# Moved to the dedicated legend axis, centered vertically
ax_leg.legend(handles=legend_items, loc='center', ncol=1, frameon=False, fontsize=LEGEND_FONT_SIZE)

# Removed ax2.set_title("Anatomical Weights", ...) per your instruction to maximize space

# ──────────────────────────────────────────────────────────────
# PLOT 3: SNR Horizontal Lollipop Chart
# ──────────────────────────────────────────────────────────────
df_plot3 = df_bootstrap.copy()
df_plot3 = df_plot3.sort_values('SNR', ascending=False).reset_index(drop=True)

colors_with_stops = [
    (0.00, '#b0b0b0'), # Dull Gray for low SNR
    (0.68, '#d0d0d0'), # Light Gray up to Z ~ 1.6
    (0.90, '#e6e585'), # Soft Muted Yellow approaching Z = 1.645
    (0.949, '#ffd700'), # Bright Yellow right before Z = 1.96
    (0.95, '#ff7f0e'), # [JUMP TO DISTINCT COLOR] Vivid Orange/Gold at Z >= 1.96
    (1.00, '#d62728')  # Deep Crimson/Red for extreme Z
]

cmap = mcolors.LinearSegmentedColormap.from_list('SignificanceCmap', colors_with_stops)
#norm = mcolors.TwoSlopeNorm(vmin=0, vmax=vmax)
#cmap = plt.get_cmap('RdYlBu')
percentiles = norm.cdf(df_plot3['SNR'])
cnorm = mcolors.Normalize(vmin=0, vmax=1)
snr_colors = cmap(cnorm(percentiles))

ax3.vlines(x=df_plot3.index, ymin=0, ymax=df_plot3['SNR'], color=snr_colors, alpha=0.6, linewidth=5)
ax3.scatter(df_plot3.index, df_plot3['SNR'], color=snr_colors, s=(85)*TICK_LABEL_FONT_SIZE, zorder=3, edgecolors='white', linewidth=1.5)

for i, val in enumerate(df_plot3['SNR']):
    rgba = snr_colors[i]
    # Perceptual luminance calculation
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    
    # Gray background = black text, Dark blue background = white text
    text_color = 'black' if luminance > 0.5 else 'white'
    ax3.text(i, val, f'{val:.2f}', ha='center', va='center', color=text_color, fontsize=LOLLIPOP_TEXT_SIZE, fontweight='bold', zorder=4)

ax3.axhline(y=1.96, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, zorder=1)

df_plot3['Feature'] = df_plot3['Feature'].apply(lambda x: x.replace('_', ' '))
df_plot3['Feature'] = df_plot3['Feature'].apply(lambda x: x.replace('asym', 'ASYM'))
ax3.set_xticks(df_plot3.index)
ax3.set_xticklabels(df_plot3['Feature'], fontsize=TICK_LABEL_FONT_SIZE, rotation=45, ha='right')
ax3.tick_params(axis='y', labelsize=TICK_LABEL_FONT_SIZE)
ax3.set_ylabel('Bootstrap Ratio', fontsize=AXIS_LABEL_FONT_SIZE, labelpad=15)
ax3.set_ylim(0, 3.5)

ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.spines['bottom'].set_visible(False)
ax3.spines['left'].set_color('#dddddd')
ax3.tick_params(axis='x', length=0)
ax3.grid(axis='y', linestyle=':', alpha=0.4)
ax3.set_anchor('N')

ax3.set_title('Feature Stability (Bootstrap Ratio)', fontsize=TITLE_FONT_SIZE, pad=15)

# ──────────────────────────────────────────────────────────────
# 4. SAVE FINAL COMBINED PLOT
# ──────────────────────────────────────────────────────────────
plt.savefig("combined_figure.png", dpi=FIG_DPI, bbox_inches='tight')