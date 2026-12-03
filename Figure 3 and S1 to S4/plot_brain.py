import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
from skimage import measure
import os

# --- 1. CONFIGURATION ---
week = 39 # Change to the week you are rendering
CURDIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURDIR)
atlas_filename = os.path.join(ROOT, 'Skele_Atlas', f'{week}wk_DTI_SS_atlas_labels.nii')

# Visualization Settings
TRACT_STEP = 1           
TRACT_ALPHA = 1.0        
SHELL_STEP = 1           
SHELL_ALPHA = 0.08       
SHELL_COLOR = 'black'    

ZOOM_SCALE = 1.2

groups = {
    'Blue (Dorsal)': {'ids': [25, 26], 'color': (0.000, 0.500, 0.500)},   
    'Red (Ventral)': {'ids': [27, 28, 45, 46, 57, 58], 'color': (0.650, 0.000, 0.200)}, 
    'Green (Comm.)': {'ids': [1, 2, 23, 24], 'color': (0.750, 0.450, 0.000)} 
}

groups = {
    'EC': {'ids': [27, 28], 'color': (0.000, 0.500, 0.500)},
}

# --- 2. DATA LOADING & STANDARDIZATION ---
print(f"Loading atlas: {atlas_filename}...")
atlas_img = nib.load(atlas_filename)

# FIX 1: FORCE CANONICAL ORIENTATION (RAS)
# This aligns all brains so X=Right, Y=Anterior, Z=Superior
print("Standardizing orientation to RAS...")
atlas_img = nib.as_closest_canonical(atlas_img)
atlas_data = np.round(atlas_img.get_fdata()).astype(int)

# --- 3. HELPER: MESH GENERATION ---
def add_mesh(ax, mask_data, color, step_size, alpha=1.0, is_shell=False):
    if not np.any(mask_data): return
    try:
        verts, faces, _, _ = measure.marching_cubes(mask_data, level=0.5, step_size=step_size)
        mesh = Poly3DCollection(verts[faces])
        if is_shell:
            mesh.set_facecolor([0.9, 0.9, 0.9, alpha]) 
            mesh.set_edgecolor('none')                 
        else:
            mesh.set_facecolor(color)
            mesh.set_edgecolor('none')
            mesh.set_alpha(alpha)
        ax.add_collection3d(mesh)
    except Exception: pass

# --- 4. PLOTTING ---
print("Initializing 3D Environment...")
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Render Solid Tracts
for name, prop in groups.items():
    add_mesh(ax, np.isin(atlas_data, prop['ids']), prop['color'], TRACT_STEP, TRACT_ALPHA)

# Render Glass Shell
whole_brain_mask = atlas_data > 0
add_mesh(ax, whole_brain_mask, SHELL_COLOR, SHELL_STEP, SHELL_ALPHA, is_shell=True)

# --- 5. FIX 2: AUTO-CENTERING ---
# Find the geometric center of the brain data
coords = np.argwhere(whole_brain_mask)
x_min, y_min, z_min = coords.min(axis=0)
x_max, y_max, z_max = coords.max(axis=0)
centroid = (coords.max(axis=0) + coords.min(axis=0)) / 2
max_range = np.array([x_max-x_min, y_max-y_min, z_max-z_min]).max() / 2.0

# Set limits centered on the BRAIN, not the image volume
ax.set_xlim(centroid[0] - max_range, centroid[0] + max_range)
ax.set_ylim(centroid[1] - max_range, centroid[1] + max_range)
ax.set_zlim(centroid[2] - max_range, centroid[2] + max_range)

# --- 6. STANDARD VIEW ---
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.axis('off')

# Standard Anatomical View (3/4 Profile)
# Since we forced RAS, 135/30 should look consistent for everyone.
ax.view_init(elev=30, azim=135)

# --- 7. ZOOM FUNCTION ---
def on_scroll(event):
    if event.inaxes != ax: return
    xlim = ax.get_xlim(); ylim = ax.get_ylim(); zlim = ax.get_zlim()
    scale = 1/ZOOM_SCALE if event.button == 'up' else ZOOM_SCALE
    ax.set_xlim([x * scale for x in xlim])
    ax.set_ylim([y * scale for y in ylim])
    ax.set_zlim([z * scale for z in zlim])
    fig.canvas.draw_idle()

fig.canvas.mpl_connect('scroll_event', on_scroll)

print("\nDone! Orientation standardized.")
output_path = os.path.join(CURDIR, f'wk{week}_standardized_render.png')
print(f"Saving to: {output_path}")

from PIL import Image, ImageEnhance
import io
buf = io.BytesIO()
plt.savefig(buf, dpi=600, bbox_inches='tight', facecolor=fig.get_facecolor())
img = Image.open(buf)
gamma = 2.0 

# 3. Apply Gamma Correction formula: 255 * ((pixel/255) ^ gamma)
def apply_gamma(p):
    return int(255 * (p / 255) ** gamma)

# Apply this function to every pixel
img_output = img.point(apply_gamma)
img_output.save(output_path)
print("Image saved with reduced contrast for better visualization.")

# plt.show()