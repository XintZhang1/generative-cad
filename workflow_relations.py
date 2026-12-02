"""Batch-check learned bore-diameter proposals over independent local rebindings."""

import numpy as np


def batch_bores(actions, bindings, quantities):
    """Keep opaque operands intact and evaluate many candidate/variant pairs in metres.

    bindings maps a symbol to a 1-D vector, one value per common edit scenario.
    Invalid candidates have false admission and NaN values. Only the specific
    three-dimensional workflow bore expression is admitted by this operator.
    """
    names = list(bindings)
    if not names:
        raise ValueError("A binding bank is required")
    values = np.asarray([bindings[k] for k in names], dtype=np.float64)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Bindings must share a finite vector of edit scenarios")
    index = {
        name: i for i, name in enumerate(names) if quantities.get(name) == "length"
    }
    output = np.full((len(actions), values.shape[1]), np.nan)
    valid = np.zeros(len(actions), dtype=bool)
    by_expression = {}
    for i, action in enumerate(actions):
        if (
            len(action) == 4
            and action[:2] == ["OP.derive_bore", "REL.sum"]
            and action[2] in index
            and action[3] in index
        ):
            # Addition is commutative; preserve both original symbol names on the action itself.
            pair = tuple(sorted((index[action[2]], index[action[3]])))
            by_expression.setdefault(pair, []).append(i)
    if by_expression:
        with np.errstate(over="ignore", invalid="ignore"):
            pairs = np.asarray(list(by_expression))
            sums = values[pairs[:, 0]] + values[pairs[:, 1]]
        for row, indices in enumerate(by_expression.values()):
            if np.isfinite(sums[row]).all() and (sums[row] > 0).all():
                output[indices] = sums[row]
                valid[indices] = True
    return valid, output
