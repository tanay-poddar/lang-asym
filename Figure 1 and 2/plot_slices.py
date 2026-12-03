import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

PATH = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(PATH)
os.chdir(PATH)

WEEK = '39'

# Metric metadata for labeling
METRIC_INFO = {
    'FA': {
        'name': 'Fractional Anisotropy (FA)',
        'description': 'Directionality of diffusion / Tract integrity',
        'file_prefix': 'all_FA_skeletonised_'
    },
    'MD': {
        'name': 'Mean Diffusivity (MD)',
        'description': 'Overall magnitude of water diffusion (Trace/3)',
        'file_prefix': 'all_TR_skeletonised_'
    },
    'RD': {
        'name': 'Radial Diffusivity (RD)',
        'description': 'Perpendicular diffusion / Myelin integrity',
        'file_prefix': 'all_RD_skeletonised_'
    },
    'AD': {
        'name': 'Axial Diffusivity (AD)',
        'description': 'Parallel diffusion / Axonal integrity',
        'file_prefix': 'all_AD_skeletonised_'
    }
}

# 1. Load Atlas Label once
atlas_path = os.path.join(PARENT, f"{WEEK}wk_DTI_SS_atlas_labels.nii")
niilabels = nib.load(atlas_path)
imglabels = np.asanyarray(niilabels.dataobj)
brain_mask = imglabels > 0

# 2. Setup Figure (1 row, 4 columns side by side)
fig, axes = plt.subplots(1, 4, figsize=(20, 5), constrained_layout=True)

for ax, (metric_key, info) in zip(axes, METRIC_INFO.items()):
    skele_path = os.path.join(PARENT, 'Skele_Atlas', f"{info['file_prefix']}{WEEK}wk.nii.gz")
    nii4D = nib.load(skele_path)
    img4D = np.asanyarray(nii4D.dataobj)

    # Convert TR (Trace) to MD if needed
    if metric_key == 'MD':
        img4D = img4D / 3.0

    # Mean across 4th dimension (subjects/timepoints)
    mean_img = np.mean(img4D, axis=-1)

    # Fill internal non-brain regions / holes within bounds if necessary
    for z in range(mean_img.shape[2]):
        for y in range(mean_img.shape[1]):
            valid_x = np.where(brain_mask[:, y, z])[0]
            if valid_x.size > 0:
                left, right = valid_x[0], valid_x[-1]
                # Keep inside voxels valid; zero-out non-labeled internal regions
                internal_slice = mean_img[left:right + 1, y, z]
                internal_mask = brain_mask[left:right + 1, y, z]
                internal_slice[~internal_mask] = 0

    # Apply 3D spatial smoothing via normalized convolution
    # (Avoids smoothing NaNs into the tissue without corrupting spatial coordinates)
    valid_data_mask = brain_mask.astype(float)
    smoothed_data = gaussian_filter(np.nan_to_num(mean_img), sigma=1.0)
    smoothed_weights = gaussian_filter(valid_data_mask, sigma=1.0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        smoothed_img = np.where(smoothed_weights > 0.05, smoothed_data / smoothed_weights, np.nan)

    # Extract mid-axial slice
    mid_z = smoothed_img.shape[2] // 2
    slice_2d = np.rot90(smoothed_img[:, :, mid_z])

    # Plot
    im = ax.imshow(slice_2d, cmap='gray', interpolation='nearest')
    ax.set_title(f"{info['name']}\n({info['description']})", fontsize=11, fontweight='bold', pad=10)
    ax.axis('off')

plt.show()
# save as transparent PNG with 300 dpi
png_path = os.path.join(PATH, f"DTI_Skeletons_{WEEK}wk.png")
fig.savefig(png_path, dpi=300, transparent=True)

# import os
# import numpy as np
# import nibabel as nib
# import matplotlib.pyplot as plt

# PATH = os.path.dirname(os.path.abspath(__file__))
# PARENT = os.path.dirname(PATH)
# WEEK = '39'

# METRIC_CONFIG = {
#     'FA': {
#         'file': f'all_FA_skeletonised_{WEEK}wk.nii.gz',
#         'title': 'FA Skeleton',
#         'scale': 1.0,
#         'vmin': 0.2,   # Standard TBSS threshold (often FA >= 0.2)
#         'vmax': 0.8,
#         'cmap': 'gray'  # 'viridis', 'plasma', or 'hot'
#     },
#     'MD': {
#         'file': f'all_TR_skeletonised_{WEEK}wk.nii.gz',
#         'title': 'MD Skeleton',
#         'scale': 1.0 / 3.0,
#         'vmin': 0.0004,
#         'vmax': 0.0012,
#         'cmap': 'plasma'
#     },
#     'RD': {
#         'file': f'all_RD_skeletonised_{WEEK}wk.nii.gz',
#         'title': 'RD Skeleton',
#         'scale': 1.0,
#         'vmin': 0.0003,
#         'vmax': 0.0010,
#         'cmap': 'plasma'
#     },
#     'AD': {
#         'file': f'all_AD_skeletonised_{WEEK}wk.nii.gz',
#         'title': 'AD Skeleton',
#         'scale': 1.0,
#         'vmin': 0.0006,
#         'vmax': 0.0016,
#         'cmap': 'plasma'
#     }
# }

# fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='black')

# for ax, (metric, config) in zip(axes, METRIC_CONFIG.items()):
#     skele_path = os.path.join(PARENT, 'Skele_Atlas', config['file'])
#     nii4D = nib.load(skele_path)
#     img4D = np.asanyarray(nii4D.dataobj)

#     # Average over subjects if 4D
#     mean_skeleton = np.mean(img4D, axis=-1) if img4D.ndim == 4 else img4D
#     mean_skeleton = mean_skeleton * config['scale']

#     # Slice at mid-brain level
#     mid_z = mean_skeleton.shape[2] // 2
#     slice_2d = np.rot90(mean_skeleton[:, :, mid_z])

#     # Convert non-skeleton voxels (zeros) to NaN so background is clean
#     masked_slice = np.where(slice_2d > 0, slice_2d, np.nan)

#     # Set background color to black
#     ax.set_facecolor('black')

#     im = ax.imshow(
#         masked_slice, 
#         cmap=config['cmap'], 
#         vmin=config['vmin'], 
#         vmax=config['vmax'], 
#         interpolation='nearest'
#     )
    
#     ax.set_title(config['title'], color='white', fontsize=12, fontweight='bold', pad=10)
#     ax.axis('off')

#     cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     cbar.ax.tick_params(labelsize=9, colors='white')
#     cbar.outline.set_edgecolor('white')

# plt.subplots_adjust(wspace=0.1, left=0.02, right=0.98)
# plt.show()