"""Intersect a measured pipe run with a transverse station."""


import numpy as np


def crossing(line, x):
    matches = []
    for item in line["items"]:
        a, b = np.asarray(item["a_m"]), np.asarray(item["b_m"])
        if (
            item["kind"] == "straight"
            and abs(item["axis_a"][0]) > 0.999999
            and min(a[0], b[0]) < x < max(a[0], b[0])
        ):
            matches.append(
                (item, (a + (b - a) * ((x - a[0]) / (b[0] - a[0]))).tolist())
            )
    if len(matches) != 1:
        raise ValueError(
            f"Division at {x} must cross exactly one normal straight in {line['system']}."
        )
    return matches[0]
