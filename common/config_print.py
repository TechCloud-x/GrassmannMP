
from __future__ import annotations

import numpy as np
from common import variables as V


def _is_config_attr(name: str, value) -> bool:
    if not name.isupper():
        return False
    if name.startswith("_"):
        return False
    if callable(value):
        return False
    return True


def _fmt_value(value) -> str:
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=4, suppress_small=True, separator=", ")
    if isinstance(value, dict):
        inner = ", ".join(f"{k!r}: {v}" for k, v in value.items())
        return "{" + inner + "}"
    return repr(value)


def print_config(experiment_name: str) -> None:
    items = [
        (name, getattr(V, name))
        for name in dir(V)
        if _is_config_attr(name, getattr(V, name))
    ]
    items.sort(key=lambda kv: kv[0])
    width = max((len(k) for k, _ in items), default=0)

    header = f"  Experiment configuration :: {experiment_name}  "
    bar = "=" * max(len(header), 72)
    print(bar)
    print(header.center(len(bar)))
    print(bar)
    for name, value in items:
        print(f"  {name.ljust(width)} = {_fmt_value(value)}")
    print(bar, flush=True)
