"""
Quantitative XAI evaluation: faithfulness masking, insertion/deletion curves,
cross-method agreement (Spearman), and explanation stability under input noise.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from scipy.stats import spearmanr
from typing import Callable, Dict, List, Optional, Tuple, Union

from xai_utils import preprocess_input


def _align_map(m: np.ndarray, ref_shape: Tuple[int, int]) -> np.ndarray:
    if m.shape == ref_shape:
        return m.astype(np.float64)
    return cv2.resize(m.astype(np.float64), (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_LINEAR)


def predict_probability(model: nn.Module, matrix_hw: np.ndarray, device: str) -> float:
    t = (
        torch.tensor(matrix_hw, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    with torch.no_grad():
        return torch.sigmoid(model(t)).item()


def deletion_curve(
    matrix_hw: np.ndarray,
    importance_hw: np.ndarray,
    model: nn.Module,
    device: str,
    fractions: Optional[np.ndarray] = None,
    baseline: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask pixels in descending importance order; return fraction masked vs P(class)."""
    imp = _align_map(importance_hw, matrix_hw.shape)
    h, w = matrix_hw.shape
    n = h * w
    order = np.argsort(-imp.ravel())
    flat = matrix_hw.ravel().astype(np.float64).copy()
    if fractions is None:
        fractions = np.linspace(0.0, 1.0, 21)
    probs = []
    for frac in fractions:
        k = int(np.clip(frac * n, 0, n))
        masked = flat.copy()
        masked[order[:k]] = baseline
        probs.append(predict_probability(model, masked.reshape(h, w), device))
    return np.asarray(fractions), np.asarray(probs)


def insertion_curve(
    matrix_hw: np.ndarray,
    importance_hw: np.ndarray,
    model: nn.Module,
    device: str,
    fractions: Optional[np.ndarray] = None,
    baseline: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Start from baseline; reveal pixels in descending importance order."""
    imp = _align_map(importance_hw, matrix_hw.shape)
    h, w = matrix_hw.shape
    n = h * w
    order = np.argsort(-imp.ravel())
    orig = matrix_hw.ravel().astype(np.float64)
    if fractions is None:
        fractions = np.linspace(0.0, 1.0, 21)
    probs = []
    for frac in fractions:
        k = int(np.clip(frac * n, 0, n))
        canvas = np.full(n, baseline, dtype=np.float64)
        canvas[order[:k]] = orig[order[:k]]
        probs.append(predict_probability(model, canvas.reshape(h, w), device))
    return np.asarray(fractions), np.asarray(probs)


def faithfulness_masking(
    matrix_hw: np.ndarray,
    importance_hw: np.ndarray,
    model: nn.Module,
    device: str,
    mask_fraction: float = 0.1,
    baseline: float = 0.0,
) -> Dict[str, float]:
    """|Δp| for masking top-, bottom-, and random-importance pixels (same count)."""
    imp = _align_map(importance_hw, matrix_hw.shape)
    h, w = matrix_hw.shape
    n = h * w
    k = max(1, int(mask_fraction * n))
    flat = matrix_hw.ravel().astype(np.float64).copy()
    p0 = predict_probability(model, flat.reshape(h, w), device)

    order_high_first = np.argsort(-imp.ravel())
    order_low_first = np.argsort(imp.ravel())

    def drop_for_indices(idxs: np.ndarray) -> float:
        m = flat.copy()
        m[idxs[:k]] = baseline
        p1 = predict_probability(model, m.reshape(h, w), device)
        return abs(p0 - p1)

    drop_top = drop_for_indices(order_high_first)
    drop_bottom = drop_for_indices(order_low_first)
    rng = np.random.default_rng(0)
    random_idx = rng.choice(n, size=k, replace=False)
    m = flat.copy()
    m[random_idx] = baseline
    drop_random = abs(p0 - predict_probability(model, m.reshape(h, w), device))

    return {
        "p_baseline": float(p0),
        "abs_delta_prob_mask_top": float(drop_top),
        "abs_delta_prob_mask_bottom": float(drop_bottom),
        "abs_delta_prob_mask_random": float(drop_random),
        "faithfulness_margin": float(drop_top - drop_bottom),
    }


def curve_auc(fractions: np.ndarray, values: np.ndarray) -> float:
    return float(np.trapz(np.asarray(values, dtype=np.float64), np.asarray(fractions, dtype=np.float64)))


def pairwise_spearman(maps: Dict[str, np.ndarray], ref_shape: Tuple[int, int]) -> Dict[str, float]:
    names = list(maps.keys())
    aligned = {k: _align_map(maps[k], ref_shape).ravel() for k in names}
    out: Dict[str, float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r, _ = spearmanr(aligned[a], aligned[b], nan_policy="omit")
            out[f"spearman_{a}_vs_{b}"] = float(r) if np.isfinite(r) else 0.0
    return out


def explanation_stability(
    heatmap_fn: Callable[[np.ndarray], np.ndarray],
    matrix_hw: np.ndarray,
    n_perturbations: int = 8,
    noise_std: float = 0.03,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    base = heatmap_fn(matrix_hw).ravel()
    cors: List[float] = []
    for _ in range(n_perturbations):
        noise = rng.standard_normal(matrix_hw.shape).astype(np.float64) * noise_std
        pert = np.clip(matrix_hw.astype(np.float64) + noise, 0.0, 1.0)
        other = heatmap_fn(pert.astype(np.float32)).ravel()
        r, _ = spearmanr(base, other, nan_policy="omit")
        if np.isfinite(r):
            cors.append(float(r))
    if not cors:
        return {"stability_spearman_mean": 0.0, "stability_spearman_std": 0.0}
    return {
        "stability_spearman_mean": float(np.mean(cors)),
        "stability_spearman_std": float(np.std(cors)),
    }


def compute_maps_bundle(
    model: nn.Module,
    input_tensor: torch.Tensor,
    matrix_hw: np.ndarray,
    device: str,
) -> Dict[str, np.ndarray]:
    from xai_gradcam import GradCAMExplainer
    from xai_integrated_gradients import IntegratedGradientsExplainer
    from xai_saliency import SaliencyMapExplainer

    shape = matrix_hw.shape
    it = input_tensor.detach().to(device)

    ig = IntegratedGradientsExplainer(model, device=device)
    attr = ig.explain(it, matrix_hw)["attribution"]

    sal = SaliencyMapExplainer(model, device=device)
    abs_g = sal.compute_saliency(it, method="abs_gradient")

    gc = GradCAMExplainer(model, device=device)
    cam = gc.generate_cam(it)

    return {
        "integrated_gradients": _align_map(attr, shape),
        "saliency_abs": _align_map(abs_g, shape),
        "gradcam": _align_map(cam, shape),
    }


def evaluate_from_maps(
    model: nn.Module,
    matrix_hw: np.ndarray,
    device: str,
    maps: Dict[str, np.ndarray],
    reference_map: str = "integrated_gradients",
    mask_fraction: float = 0.1,
) -> Dict[str, float]:
    """Metrics given precomputed attribution maps (same keys as compute_maps_bundle)."""
    from xai_integrated_gradients import IntegratedGradientsExplainer

    ref = maps.get(reference_map, maps["integrated_gradients"])

    fr, del_p = deletion_curve(matrix_hw, ref, model, device)
    _, ins_p = insertion_curve(matrix_hw, ref, model, device)

    faith = faithfulness_masking(matrix_hw, ref, model, device, mask_fraction=mask_fraction)
    agree = pairwise_spearman(maps, matrix_hw.shape)

    ig_expl = IntegratedGradientsExplainer(model, device=device)

    def ig_map_fixed(m: np.ndarray) -> np.ndarray:
        tt = (
            torch.tensor(m, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        return ig_expl.compute_integrated_gradients(tt)

    stab = explanation_stability(ig_map_fixed, matrix_hw.astype(np.float32))

    return {
        "deletion_prob_drop": float(del_p[0] - del_p[-1]),
        "insertion_prob_gain": float(ins_p[-1] - ins_p[0]),
        "auc_prob_vs_fraction_deletion": curve_auc(fr, del_p),
        "auc_prob_vs_fraction_insertion": curve_auc(fr, ins_p),
        **faith,
        **agree,
        **stab,
    }


def evaluate_sample(
    model: nn.Module,
    input_tensor: torch.Tensor,
    matrix_hw: np.ndarray,
    device: str,
    reference_map: str = "integrated_gradients",
    mask_fraction: float = 0.1,
) -> Dict[str, float]:
    maps = compute_maps_bundle(model, input_tensor, matrix_hw, device)
    return evaluate_from_maps(
        model, matrix_hw, device, maps, reference_map=reference_map, mask_fraction=mask_fraction
    )


def aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out


def run_random_benchmark(
    model: nn.Module,
    device: str,
    n_samples: int = 5,
    matrix_shape: Tuple[int, int] = (200, 200),
    seed: int = 0,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for _ in range(n_samples):
        raw = rng.standard_normal(matrix_shape).astype(np.float32)
        t, resized = preprocess_input(raw)
        rows.append(evaluate_sample(model, t, resized, device))
    return rows, aggregate_metrics(rows)


def deletion_insertion_figure(
    matrix_hw: np.ndarray,
    importance_hw: np.ndarray,
    model: nn.Module,
    device: str,
):
    """Matplotlib figure: deletion + insertion probability vs fraction (for UI or saving)."""
    import matplotlib.pyplot as plt

    fr, del_p = deletion_curve(matrix_hw, importance_hw, model, device)
    _, ins_p = insertion_curve(matrix_hw, importance_hw, model, device)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fr, del_p, "o-", label="Deletion (mask salient first)", linewidth=2)
    ax.plot(fr, ins_p, "s-", label="Insertion (reveal salient first)", linewidth=2)
    ax.set_xlabel("Fraction of pixels")
    ax.set_ylabel("Predicted probability")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Faithfulness curves (reference map)")
    plt.tight_layout()
    return fig


def attribution_maps_figure(
    matrix_hw: np.ndarray,
    maps: Dict[str, np.ndarray],
):
    """2x2 panel: input + IG + saliency + Grad-CAM (aligned to matrix shape)."""
    import matplotlib.pyplot as plt

    shape = matrix_hw.shape
    ig = _align_map(maps["integrated_gradients"], shape)
    sal = _align_map(maps["saliency_abs"], shape)
    gc = _align_map(maps["gradcam"], shape)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    titles_data = [
        ("Input (normalized)", matrix_hw),
        ("Integrated gradients", ig),
        ("|Saliency|", sal),
        ("Grad-CAM (upsampled)", gc),
    ]
    for ax, (title, data) in zip(axes.flat, titles_data):
        im = ax.imshow(data, cmap="magma", vmin=data.min(), vmax=data.max())
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.suptitle("XAI attribution maps", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def faithfulness_masking_bar_figure(metrics: Dict[str, float]):
    """Bar chart for |Δp| when masking top / bottom / random pixels."""
    import matplotlib.pyplot as plt

    labels = ["Mask top\n(salient)", "Mask bottom\n(non-salient)", "Mask random"]
    keys = [
        "abs_delta_prob_mask_top",
        "abs_delta_prob_mask_bottom",
        "abs_delta_prob_mask_random",
    ]
    vals = [metrics.get(k, 0.0) for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#c0392b", "#27ae60", "#7f8c8d"]
    ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("|Δ predicted probability|")
    ax.set_title("Faithfulness: prediction change when masking pixels")
    ax.set_ylim(0, max(0.05, max(vals) * 1.15) if vals else 0.1)
    plt.tight_layout()
    return fig


def export_xai_visual_bundle(
    model: nn.Module,
    input_tensor: torch.Tensor,
    matrix_hw: np.ndarray,
    device: str,
    output_dir: Union[str, Path],
) -> Dict[str, float]:
    """
    Save PNG figures for one sample into output_dir:
    - xai_deletion_insertion.png
    - xai_attribution_maps.png
    - xai_faithfulness_masking.png
    Returns scalar metrics dict (same as evaluate_from_maps).
    """
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    maps = compute_maps_bundle(model, input_tensor, matrix_hw, device)
    metrics = evaluate_from_maps(model, matrix_hw, device, maps)

    fig1 = deletion_insertion_figure(
        matrix_hw, maps["integrated_gradients"], model, device
    )
    fig1.savefig(out / "xai_deletion_insertion.png", dpi=200, bbox_inches="tight")
    plt.close(fig1)

    fig2 = attribution_maps_figure(matrix_hw, maps)
    fig2.savefig(out / "xai_attribution_maps.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)

    fig3 = faithfulness_masking_bar_figure(metrics)
    fig3.savefig(out / "xai_faithfulness_masking.png", dpi=200, bbox_inches="tight")
    plt.close(fig3)

    return metrics
