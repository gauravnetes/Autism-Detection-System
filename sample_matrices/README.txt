Sample connectivity matrices for UI testing
============================================

Folders:
  ASD/      - filenames suggest autism cohort (synthetic data only)
  CONTROL/  - filenames suggest control cohort (synthetic data only)

Each file is a 200x200 float32 matrix (symmetric-ish, tanh-bounded).
They are NOT real patient data — replace with your processed_data exports for research.

Regenerate:  python scripts/create_sample_matrices.py
