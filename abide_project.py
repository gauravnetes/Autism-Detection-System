# A
from nilearn.datasets import fetch_abide_pcp

# Download only 5 subjects for testing (change/remove n_subjects for full dataset)
abide_data = fetch_abide_pcp(
    pipeline='cpac',
    derivatives=['func_preproc'],
    quality_checked=True,
    n_subjects=5
)

print(len(abide_data.func_preproc))        # number of fMRI scans
print(abide_data.phenotypic[:5])           # first 5 rows of subject info


# B
import pandas as pd

phenotypic_df = pd.DataFrame(abide_data.phenotypic)
print(phenotypic_df.head())

# Count ASD vs Control
print("ASD vs Control count:")
print(phenotypic_df['DX_GROUP'].value_counts())


# C
import nibabel as nib

fmri_file = abide_data.func_preproc[0]   # first subject’s file
img = nib.load(fmri_file)

print("fMRI dimensions (x, y, z, time):")
print(img.shape)   # dimensions of fMRI data


# D
from nilearn import plotting

plotting.plot_epi(img, title="First Subject fMRI Slice")
plotting.show()


# E
import matplotlib.pyplot as plt

phenotypic_df['AGE_AT_SCAN'].hist(by=phenotypic_df['DX_GROUP'], bins=20)
plt.suptitle("Age Distribution: ASD vs Control")
plt.show()
