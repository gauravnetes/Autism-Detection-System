from nilearn.datasets import fetch_abide_pcp
import nibabel as nib
from nilearn import plotting
from nilearn.image import index_img

# Download only 5 subjects for testing
abide_data = fetch_abide_pcp(
    pipeline='cpac',
    derivatives=['func_preproc'],
    quality_checked=True,
    n_subjects=5
)

print("Number of scans:", len(abide_data.func_preproc))
print("First 5 rows of phenotypic data:")
print(abide_data.phenotypic[:5])

# Load one fMRI scan
fmri_file = abide_data.func_preproc[0]
img = nib.load(fmri_file)
print("fMRI shape (x, y, z, time):", img.shape)

# Extract the first 3D volume from 4D
first_volume = index_img(img, 0)

# Plot a slice
plotting.plot_epi(first_volume, title="First Subject fMRI (First Volume)")
plotting.show()
