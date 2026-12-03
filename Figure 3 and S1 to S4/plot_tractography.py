import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
import matplotlib.cm as cm
import os
import pyvista as pv


# 1. Load Data
PATH = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(PATH)
os.chdir(PATH)

week = 39
view = 'Sagittal'  # Change to 'Sagittal' or 'Axial' for different views
only_tract = 'TAP'  # Change to 'SLF', 'EC', 'CC', 'IFO', 'UNC', or 'TAP' for specific tracts
add_shell = False  # Set to True to add a whole brain shell for context

# Coronal (90, 0), Sagittal (180, 0), Axial (90, -90)
views = {
    'Coronal': {'azimuth': 90, 'elevation': 0, 'roll': 180},
    'Sagittal': {'azimuth': 180, 'elevation': 0, 'roll': 90},
    'Axial': {'azimuth': 90, 'elevation': -90, 'roll': 0}
}

atlas_img = nib.load(os.path.join(PARENT, 'Skele_Atlas', f'{week}wk_DTI_SS_atlas_labels.nii'))
fa_img = nib.load(os.path.join(PARENT, 'Skele_Atlas', 'all_FA_skeletonised_39wk.nii.gz'))

atlas_data = np.round(atlas_img.get_fdata()).astype(int)
# Assuming FA data is 4D (x, y, z, subject/time), average to 3D
fa_data = np.mean(fa_img.get_fdata(), axis=-1) 

from scipy.ndimage import gaussian_filter
fa_data = gaussian_filter(fa_data, sigma=2)


# 2. Extract specific tract (e.g., ID 27)

groups = {
    'SLF': {'ids': [25, 26], 'color': '#D81B60'},  # Deep Pink
    'EC':  {'ids': [27, 28], 'color': '#1E88E5'},  # Bright Blue
    'CC':  {'ids': [1, 2],   'color': '#FFC107'},  # Amber
    'IFO': {'ids': [45, 46], 'color': '#004D40'},  # Dark Teal
    'UNC': {'ids': [57, 58], 'color': '#00E5FF'},  # Cyan
    'TAP': {'ids': [23, 24], 'color': '#673AB7'},  # Deep Purple
}

groups = {
    'SLF': {'ids': [25, 26], 'color': 'red'},  # Deep Pink
    'EC':  {'ids': [27, 28], 'color': 'red'},  # Bright Blue
    'CC':  {'ids': [1, 2],   'color': 'gray'},  # Amber
    'IFO': {'ids': [45, 46], 'color': 'blue'},  # Dark Teal
    'UNC': {'ids': [57, 58], 'color': 'blue'},  # Cyan
    'TAP': {'ids': [23, 24], 'color': 'blue'},  # Deep Purple
}


# 5. Render
plotter = pv.Plotter(off_screen=True, window_size=[1920, 1080])

for group_name, group_info in groups.items():
    if only_tract == group_name or not only_tract:
        tract_id = group_info['ids']
        color = group_info['color']
        tract_mask = (np.isin(atlas_data, tract_id)).astype(int)
        masked_fa = fa_data * tract_mask
    else:
        continue

    grid = pv.ImageData()
    grid.dimensions = np.array(tract_mask.shape)
    grid.spacing = (1, 1, 1) # Replace with actual voxel dimensions if available

    # PyVista (VTK) expects Fortran ordering (column-major) when flattening arrays
    grid.point_data['TractMask'] = tract_mask.flatten(order='F')
    grid.point_data['FA'] = fa_data.flatten(order='F')
    grid.point_data['MaskedFA'] = masked_fa.flatten(order='F')

    # 4. Generate the surface mesh
    # Contour extracts the boundary where TractMask equals 0.5
    # PyVista automatically samples all other point_data (like FA_Value) onto this new mesh
    mesh = grid.contour(isosurfaces=[0.01], scalars='TractMask')  # Using MaskedFA to ensure we only get the tract surface
    smooth_mesh = mesh.smooth(n_iter=500, relaxation_factor=0.01, boundary_smoothing=True)
    # Add the mesh, instructing it to color by the FA_Value array it inherited
    plotter.add_mesh(smooth_mesh, 
                 color=color, specular=0.5)


# Add a whole brain shell for context
if add_shell:
    whole_brain_mask = (atlas_data > 0).astype(int)
    whole_brain_mesh = pv.ImageData()
    whole_brain_mesh.dimensions = np.array(whole_brain_mask.shape)
    whole_brain_mesh.spacing = (1, 1, 1)
    whole_brain_mesh.point_data['WholeBrainMask'] = whole_brain_mask.flatten(order='F')
    whole_brain_surface = whole_brain_mesh.contour(isosurfaces=[0.5], scalars='WholeBrainMask')
    smooth_whole_brain_surface = whole_brain_surface.smooth(n_iter=500, relaxation_factor=0.01, boundary_smoothing=True)        
    plotter.add_mesh(smooth_whole_brain_surface, 
                    color='lightgray', specular=0.5, opacity=0.3)

plotter.set_background('white')

plotter.view_yz()  # Set an initial view

# Apply the specific azimuth and elevation

plotter.camera.azimuth = views[view]['azimuth']
plotter.camera.elevation = views[view]['elevation']
plotter.camera.roll = views[view]['roll']
if only_tract:
    plotter.screenshot(os.path.join(PATH, f'all_{week}wk_{only_tract}_{view}standardized_render.png'), transparent_background=True, window_size=[1920, 1080])
else:
    plotter.screenshot(os.path.join(PATH, f'all_{week}wk_{view}standardized_render.png'), transparent_background=True, window_size=[1920, 1080])
#plotter.show()  # Display the interactive window
plotter.close()