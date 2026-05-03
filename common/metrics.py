
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np



def final_cumulative_regret(regret_curves: np.ndarray) -> float:

    R = np.asarray(regret_curves, dtype=float)
    return float(R[:, -1].mean())


def final_average_regret(regret_curves: np.ndarray) -> float:

    R = np.asarray(regret_curves, dtype=float)
    T = R.shape[1]
    return float((R[:, -1] / T).mean())


def regret_auc(regret_curves: np.ndarray) -> float:

    R = np.asarray(regret_curves, dtype=float)
    T = R.shape[1]
    per_trial = R.sum(axis=1) / T
    return float(per_trial.mean())


def final_cumulative_reward(reward_curves: np.ndarray) -> float:

    R = np.asarray(reward_curves, dtype=float)
    return float(R[:, -1].mean())


def per_follower_reward_variance(follower_rewards: np.ndarray) -> float:

    fr = np.asarray(follower_rewards, dtype=float)
    if fr.ndim != 3:
        raise ValueError(f"follower_rewards must be (n_trials, T, K); got {fr.shape}")
    cum_per_follower = fr.sum(axis=1)
    var_across_k = cum_per_follower.var(axis=1)
    return float(var_across_k.mean())



METRICS = [
    {
        "key": "M1",
        "label": "Final cumulative regret R(T)",
        "kind": "regret",
        "fn": final_cumulative_regret,
        "direction": "lower",
        "arrow": "↓",
        "ideal": lambda T, r_opt: 0.0,
    },
    {
        "key": "M2",
        "label": "Final average regret R(T)/T",
        "kind": "regret",
        "fn": final_average_regret,
        "direction": "lower",
        "arrow": "↓",
        "ideal": lambda T, r_opt: 0.0,
    },
    {
        "key": "M3",
        "label": "Regret AUC (time-integrated)",
        "kind": "regret",
        "fn": regret_auc,
        "direction": "lower",
        "arrow": "↓",
        "ideal": lambda T, r_opt: 0.0,
    },
    {
        "key": "M4",
        "label": "Final cumulative reward",
        "kind": "reward",
        "fn": final_cumulative_reward,
        "direction": "higher",
        "arrow": "↑",
        "ideal": lambda T, r_opt: T * r_opt,
    },
]



METRICS_MULTI = METRICS + [
    {
        "key": "M5",
        "label": "Per-follower reward variance (fairness)",
        "kind": "follower_rewards",
        "fn": per_follower_reward_variance,
        "direction": "lower",
        "arrow": "↓",
        "ideal": lambda T, r_opt: 0.0,
    },
]



def compute_metric_table(
    results: dict, horizon: int, r_opt: float, metrics_list=None,
) -> list[dict]:

    if metrics_list is None:
        metrics_list = METRICS
    rows: list[dict] = []
    for model, data in results.items():
        row = {"model": model}
        for m in metrics_list:
            kind = m["kind"]
            if kind not in data:

                row[m["key"]] = float("nan")
                continue
            row[m["key"]] = m["fn"](data[kind])
        rows.append(row)
    return rows


def _format_ideal(ideal_fn: Callable, horizon: int, r_opt: float) -> str:
    v = ideal_fn(horizon, r_opt)

    return f"{v:.6g}"


def format_metric_table(
    results: dict,
    save_path: Path,
    experiment_name: str,
    horizon: int,
    r_opt: float,
    metrics_list=None,
) -> None:

    if metrics_list is None:
        metrics_list = METRICS
    rows = compute_metric_table(results, horizon, r_opt, metrics_list=metrics_list)


    best_per_metric: dict = {}
    for m in metrics_list:
        key = m["key"]
        values = [r[key] for r in rows if not np.isnan(r[key])]
        if not values:
            best_per_metric[key] = float("nan")
            continue
        if m["direction"] == "lower":
            best_per_metric[key] = min(values)
        else:
            best_per_metric[key] = max(values)


    model_w = max(len("Model"), *(len(r["model"]) for r in rows))
    value_w = 14


    def cell(text, w, pad_char=" "):
        return text + pad_char * max(0, w - len(text))

    header_cells = [cell("Model", model_w)]
    for m in metrics_list:
        header_cells.append(cell(f"{m['key']} {m['arrow']}", value_w))
    header_line = "| " + " | ".join(header_cells) + " |"
    sep_line = "|" + "|".join("-" * (len(c) + 2) for c in header_cells) + "|"


    ideal_cells = [cell("IDEAL", model_w)]
    for m in metrics_list:
        v = _format_ideal(m["ideal"], horizon, r_opt)
        ideal_cells.append(cell(v, value_w))
    ideal_line = "| " + " | ".join(ideal_cells) + " |"

    body_lines = []
    for r in rows:
        row_cells = [cell(r["model"], model_w)]
        for m in metrics_list:
            val = r[m["key"]]
            if np.isnan(val):
                txt = "n/a"
            else:
                is_best = (not np.isnan(best_per_metric[m["key"]])
                           and np.isclose(val, best_per_metric[m["key"]]))
                txt = f"{val:.6g}"
                if is_best:
                    txt = f"**{txt}**"
            row_cells.append(cell(txt, value_w))
        body_lines.append("| " + " | ".join(row_cells) + " |")

    legend_lines = [
        f"# {experiment_name} metric results — horizon T={horizon}, r_opt={r_opt:.6g}",
        "# Direction arrows: ↓ lower is better, ↑ higher is better",
        "# Ideal values: M1/M2/M3 = 0  (perfect follower of the oracle)",
        f"#                M4 = T·r_opt = {horizon * r_opt:.6g}",
        "# Best value in each column is bolded.",
        "",
    ]


    meta_lines = ["## Metric definitions", ""]
    for m in metrics_list:
        meta_lines.append(
            f"- {m['key']} [{m['arrow']} {m['direction']} better, ideal="
            f"{_format_ideal(m['ideal'], horizon, r_opt)}] — {m['label']}"
        )
    meta_lines.append("")

    out = (
        "\n".join(legend_lines)
        + "\n".join(meta_lines)
        + "\n"
        + header_line
        + "\n"
        + sep_line
        + "\n"
        + ideal_line
        + "\n"
        + "\n".join(body_lines)
        + "\n"
    )

    Path(save_path).write_text(out, encoding="utf-8")
    print("\n" + out, flush=True)
