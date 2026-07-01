import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ──────────────────────────────────────────────────────────────
# 1. Load data
# ──────────────────────────────────────────────────────────────
os.chdir(os.path.dirname(os.path.abspath(__file__)))
bootstrap_file = "bootstrapped_anatomical_weights.csv"

# Uncomment the below line for real data, using dummy data for structure if needed
df_bootstrap = pd.read_csv(bootstrap_file)

# Convert to percentages out of 100 for the 0-100 axis
df_bootstrap['Importance'] = (df_bootstrap['Mean_Absolute_Beta'].abs() / df_bootstrap['Mean_Absolute_Beta'].abs().sum()) * 100
df_bootstrap['SNR'] = df_bootstrap['Mean_Absolute_Beta'].abs() / ((df_bootstrap['Abs_95%_CI_Upper'] - df_bootstrap['Abs_95%_CI_Lower']) / 2)

FIG_SIZE = (10, 10)
FIG_DPI  = 150

plt.rcParams.update({
    'figure.dpi':       FIG_DPI,
    'figure.figsize':   FIG_SIZE,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'font.family':      'Arial',
    'font.size':        11,
})

# ── 2. Split & parse ──────────────────────────────────────────
cov_cols = ['Gender', 'DOB_age']
df_cov   = df_bootstrap[df_bootstrap['Feature'].isin(cov_cols)].copy()
df_feat  = df_bootstrap[~df_bootstrap['Feature'].isin(cov_cols)].copy()

df_feat['Tract']  = df_feat['Feature'].apply(lambda x: x.split('_')[1] if '_' in x else x)
df_feat['Metric'] = df_feat['Feature'].apply(lambda x: x.split('_')[0] if '_' in x else x)

# ── 3. Colours & Stacking ─────────────────────────────────────
colors = {
    "FA": plt.get_cmap('OrRd')(0.7),
    "MD": plt.get_cmap('PuBu')(0.7),
    "RD": plt.get_cmap('RdPu')(0.7),
    "AD": plt.get_cmap('YlGn')(0.7),
    "Gender": "#4A5568", 
    "DOB_age": "#9BAAB8",
}

metric_stack_order = ["AD", "RD", "MD", "FA"]   # inner → outer
cov_stack_order = ["Gender", "DOB_age"]         # Gender inner, DOB_age outer

# ── 4. Sort EVERYTHING by total importance (descending) ───────
tract_total = df_feat.groupby('Tract')['Importance'].sum()
cov_total   = df_cov['Importance'].sum()

# Combine tracts and covariates into one series to sort them relative to each other
all_totals = tract_total.copy()
all_totals['Covariates'] = cov_total
all_totals = all_totals.sort_values(ascending=False)

sorted_items = all_totals.index.tolist()

# ── 5. Radial scale ───────────────────────────────────────────
inner_r      = 0.30
max_r        = 1.00
radial_range = max_r - inner_r
axis_max     = 40  

def imp_to_height(imp):
    """Convert percentage importance to radial height."""
    return (imp / axis_max) * radial_range

# ── 6. Angular layout ─────────────────────────────────────────
n_items    = len(sorted_items)
n_sectors  = n_items + 1  # +1 for the vertical spoke/axis
sector     = 2 * np.pi / n_sectors
gap_frac   = 0.08
bar_width  = sector * (1 - gap_frac)

# Spoke is at the top (0 degrees)
theta_spoke = 0.0
thetas      = [(i + 1) * sector for i in range(n_items)]

# ── 7. Create figure ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=FIG_SIZE, subplot_kw=dict(projection='polar'))
ax.set_theta_zero_location('N') # Sets 0 degrees to Top (Vertical)
ax.set_theta_direction(1)       # 1 = Counter-Clockwise direction

# 7a. Plot Bars
for ti, item in enumerate(sorted_items):
    angle = thetas[ti]
    bottom = inner_r
    total_height = 0
    
    if item == 'Covariates':
        for cov in cov_stack_order:
            imp = df_cov.loc[df_cov['Feature'] == cov, 'Importance'].sum()
            height = imp_to_height(imp)
            if height > 0:
                ax.bar(angle, height, width=bar_width, bottom=bottom,
                       color=colors[cov], linewidth=0.5, edgecolor='white',
                       align='center', zorder=2)
                bottom += height
                total_height += height
    else:
        for metric in metric_stack_order:
            val_df = df_feat[(df_feat['Tract'] == item) & (df_feat['Metric'] == metric)]
            imp = val_df['Importance'].sum() if not val_df.empty else 0
            height = imp_to_height(imp)
            if height > 0:
                ax.bar(angle, height, width=bar_width, bottom=bottom,
                       color=colors[metric], linewidth=0.5, edgecolor='white',
                       align='center', zorder=2)
                bottom += height
                total_height += height

    # Dynamic label placement
    label_radius = inner_r + total_height + (0.15 * radial_range)
    
    label_text = "Cov" if item == 'Covariates' else item
    ax.text(angle, label_radius, label_text,
            fontsize=11,
            ha='center', va='center', color='#111111')

# ── 8. Vertical % axis: concentric rings + spoke ──────────────
pct_ticks = [0, 10, 20, 30, 40]
t_full    = np.linspace(0, 2 * np.pi, 360)

# Calculate partial ring trajectory to bypass the Covariates bar
cov_idx = sorted_items.index('Covariates')
cov_angle = thetas[cov_idx]

# Start ring just past the Covariates bar and wrap counter-clockwise to the spoke at 0 (2*np.pi)
ring_start_angle = 0
ring_end_angle = cov_angle - (bar_width / 2)
t_partial = np.linspace(ring_start_angle, ring_end_angle, 200)

for pct in pct_ticks:
    r = inner_r + (pct / axis_max) * radial_range
    
    if pct <= 10:
        # 0% and 10% get full concentric rings
        ax.plot(t_full, [r] * 360, color='#cccccc', lw=0.6, linestyle='--', zorder=1)
    else:
        # >10% get partial rings to avoid crossing Covariates
        ax.plot(t_partial, [r] * len(t_partial), color='#cccccc', lw=0.6, linestyle='--', zorder=1)
    
    # Tick marks
    ax.plot([theta_spoke - 0.025, theta_spoke + 0.025], [r, r], color='#555555', lw=1.2, zorder=4)
    
    # Percentage labels 
    ax.text(theta_spoke + 0.08, r, f'{pct}%',
            fontsize=9, color='#333333',
            ha='center', va='center', zorder=5,
            bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))

# Spoke line going straight up (0 degrees)
r_spoke_top = inner_r + radial_range
ax.plot([theta_spoke, theta_spoke], [inner_r - 0.01, r_spoke_top],
        color='#888888', lw=1.0, zorder=3)


# ── 9. Clean polar axes & Legend ──────────────────────────────
ax.set_xticks([])
ax.set_yticks([])
ax.spines['polar'].set_visible(False)

# Dynamically scale plotting boundaries based on max possible height so large values do not clip
max_imp = all_totals.max()
max_bar_r = inner_r + imp_to_height(max_imp)
ax.set_ylim(0, max(max_r, max_bar_r) + 0.35)  

legend_items = [
    mpatches.Patch(color=colors[m], label=m)
    for m in ["FA", "MD", "RD", "AD"]
] + [
    mpatches.Patch(color=colors["DOB_age"], label="Age (covariate)"),
    mpatches.Patch(color=colors["Gender"],  label="Gender (covariate)"),
]

ax.legend(handles=legend_items,
          loc='lower center', bbox_to_anchor=(0.5, -0.06),
          ncol=3, frameon=False, fontsize=10)


# ── 10. Save / Show ───────────────────────────────────────────
plt.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.10)
plt.show()