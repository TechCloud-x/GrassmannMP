
from __future__ import annotations

import matplotlib.pyplot as plt
from tueplots import bundles


NEURIPS_FONT_SIZE = 45

LINE_WIDTH = 4.5
GISA_LINE_WIDTH = 7.0
GrassmannMP_LINE_WIDTH = 7.0
GAP_CASE_LINE_WIDTH = 4.0
GAP_CASE_AXVLINE_WIDTH = 3.5


def apply_neurips_style(font_size: int = NEURIPS_FONT_SIZE) -> None:

    plt.rcParams.update(bundles.neurips2024(usetex=False))
    plt.rcParams.update({
        "font.size":       font_size,
        "axes.titlesize":  font_size,
        "axes.labelsize":  font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": max(font_size - 6, 1),
        "font.weight":        "normal",
        "axes.titleweight":   "normal",
        "axes.labelweight":   "normal",
        "figure.titleweight": "normal",
        "figure.constrained_layout.use": False,
    })
