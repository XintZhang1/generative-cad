"""Symbolic source-slot vocabulary shared by process planning and archived training."""

OPS = ("free", "equal", "half", "double", "sum", "double_plus")


def expressions(sources, measure):
    choices = [(0, -1, -1)]
    travel = {}
    for i, s in enumerate(sources):
        if s["measure"] == "travel":
            travel[s["role"]] = None if s["role"] in travel else i
    for i, s in enumerate(sources):
        if s["measure"] == "travel":
            continue
        if measure != "slot_length":
            choices.extend((op, i, -1) for op in (1, 2, 3))
        elif travel.get(s["role"]) is not None:
            choices.extend((op, i, travel[s["role"]]) for op in (4, 5))
    return choices
