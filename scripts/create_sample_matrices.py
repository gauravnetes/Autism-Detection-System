"""
Create sample_matrices/ASD and sample_matrices/CONTROL with synthetic 200x200
symmetric connectivity-style .npy files for Streamlit drag-and-drop demos.

Run from project root:
  python scripts/create_sample_matrices.py
"""
from pathlib import Path

import numpy as np


def synthetic_connectivity(seed: int, contrast: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = 200
    a = rng.standard_normal((n, n)).astype(np.float32)
    sym = (a + a.T) * 0.5
    np.fill_diagonal(sym, 1.0)
    sym = np.tanh(sym * contrast).astype(np.float32)
    return sym


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "sample_matrices"
    (out / "ASD").mkdir(parents=True, exist_ok=True)
    (out / "CONTROL").mkdir(parents=True, exist_ok=True)

    for i in range(1, 5):
        np.save(out / "ASD" / f"demo_asd_{i:02d}.npy", synthetic_connectivity(3000 + i, 1.15))
        np.save(out / "CONTROL" / f"demo_control_{i:02d}.npy", synthetic_connectivity(5000 + i, 0.95))

    readme = out / "README.txt"
    readme.write_text(
        "Sample connectivity matrices for UI testing\n"
        "============================================\n\n"
        "Folders:\n"
        "  ASD/      - filenames suggest autism cohort (synthetic data only)\n"
        "  CONTROL/  - filenames suggest control cohort (synthetic data only)\n\n"
        "Each file is a 200x200 float32 matrix (symmetric-ish, tanh-bounded).\n"
        "They are NOT real patient data — replace with your processed_data exports for research.\n\n"
        "Regenerate:  python scripts/create_sample_matrices.py\n",
        encoding="utf-8",
    )
    print(f"Wrote 8 matrices + README under {out}")


if __name__ == "__main__":
    main()
