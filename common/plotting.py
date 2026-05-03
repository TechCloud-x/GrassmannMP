
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.neurips_style import (
    NEURIPS_FONT_SIZE,
    LINE_WIDTH,
    GrassmannMP_LINE_WIDTH,
    apply_neurips_style,
)


PALETTE = [
    "#c1749b", "#9c74b4", "#567ac2", "#007eba",
    "#ffb173", "#bba5af", "#ac854d", "#007667",
    "#75541e", "#ff9584",
]


MODEL_COLOR_MAP = {

    "GISA":                       "#ffb173",
    "Zhao et al. ICML 2023":      "#9c74b4",
    "NeuralUCB":                  "#567ac2",
    "Grinder":                    "#007eba",
    "GrassmannMP (Ours)":         "#c1749b",
    "Harris et al. NeurIPS 2024": "#bba5af",
    "Balcan et al. ICLR 2026":    "#ac854d",
    "Luo & Bayati. ICLR 2025":    "#007667",

    "GrassmannMP-Variant":        "#ffb173",
    "Agrawal & Goyal. ICML 2013": "#75541e",
    "UCB":                        "#ff9584",
}


LINESTYLES = [
    "-", "--", "-.", ":",
    (0, (3, 1, 1, 1)),
    (0, (5, 1)),
    (0, (1, 1)),
    (0, (3, 1, 1, 1, 1, 1)),
    (0, (5, 2, 1, 2)),
    (0, (4, 2, 2, 2)),
]

FONT_SIZE = NEURIPS_FONT_SIZE
CI_ALPHA = 0.3


def _mean_and_ci(trials: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    mean = trials.mean(axis=0)
    lo = np.percentile(trials, 2.5, axis=0)
    hi = np.percentile(trials, 97.5, axis=0)
    return mean, lo, hi


def plot_experiment(
    trials_per_model: dict,
    ylabel: str,
    title: str,
    save_path: Path,
    xlabel: str = "TimeStep (T)",
    font_size: int = FONT_SIZE,
    display_ci: bool = True,
) -> None:

    apply_neurips_style(font_size)

    fig, ax = plt.subplots(figsize=(22, 13))

    for i, (name, trials) in enumerate(trials_per_model.items()):
        trials = np.asarray(trials, dtype=float)
        if trials.ndim == 1:
            trials = trials[None, :]
        mean, lo, hi = _mean_and_ci(trials)
        x = np.arange(mean.shape[0])

        color = MODEL_COLOR_MAP.get(name, PALETTE[i % len(PALETTE)])
        linestyle = LINESTYLES[i % len(LINESTYLES)]

        is_Grassmann = "GrassmannMP (Ours)" in name
        lw = GrassmannMP_LINE_WIDTH if is_Grassmann else LINE_WIDTH



        ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=lw,
                label=name)
        if display_ci:
            ax.fill_between(x, lo, hi, color=color, alpha=CI_ALPHA,
                            linewidth=0)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, frameon=True)
    plt.tight_layout()

    save_path = Path(save_path)
    png_path = save_path.with_suffix(".png")
    pdf_path = save_path.with_suffix(".pdf")
    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, dpi=600,bbox_inches="tight")
    plt.close(fig)
