
from __future__ import annotations

import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

from common import variables as V



def experiment_output_dir(experiment_name: str) -> tuple[Path, Path]:

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_dir = Path("saved_data") / f"{experiment_name}_{stamp}"
    model_dir = Path("saved_models") / f"{experiment_name}_{stamp}"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, model_dir



def _is_pickleable(obj) -> bool:
    try:
        pickle.dumps(obj)
    except (pickle.PicklingError, TypeError):
        return False
    return True


def save_config_snapshot(model_dir: Path) -> Path:

    snapshot = {}
    for name in dir(V):
        if not name.isupper() or name.startswith("_"):
            continue
        value = getattr(V, name)
        if callable(value):
            continue
        if _is_pickleable(value):
            snapshot[name] = value

    path = Path(model_dir) / "config_snapshot.pkl"
    with open(path, "wb") as f:
        pickle.dump(snapshot, f)
    return path




def save_results_txt(
    results: dict,
    path: Path,
    experiment_name: str,
    horizon: int,
    n_trials: int,
    seed: int,
) -> None:

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {experiment_name} results | MC={n_trials} | T={horizon} | SEED={seed}\n")
        f.write("# Format: name | citation | metric_type | trial_idx | v1,v2,...,vT\n")
        for name, data in results.items():
            citation = data.get("citation", "")
            for metric_type in ("reward", "regret"):
                arr = np.asarray(data[metric_type], dtype=float)
                for trial_idx, curve in enumerate(arr):
                    vals = ",".join(f"{v:.8g}" for v in curve)
                    f.write(f"{name} | {citation} | {metric_type} | {trial_idx} | {vals}\n")


def load_results_txt(path: Path) -> dict:

    from collections import defaultdict

    staging: dict = defaultdict(lambda: {"citation": "", "reward": {}, "regret": {}})
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split(" | ")
            if len(parts) != 5:
                continue
            name, citation, metric_type, trial_idx, vals = parts
            staging[name]["citation"] = citation
            values = np.array([float(x) for x in vals.split(",")], dtype=float)
            staging[name][metric_type][int(trial_idx)] = values

    out: dict = {}
    for name, d in staging.items():
        def stack(md):
            if not md:
                return np.zeros((0,))
            keys = sorted(md.keys())
            return np.stack([md[k] for k in keys], axis=0)

        out[name] = {
            "citation": d["citation"],
            "reward": stack(d["reward"]),
            "regret": stack(d["regret"]),
        }
    return out
