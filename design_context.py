"""Symbolic design intent supplied by the operator."""


import re
from history import DesignError


def text_context(doc):
    value = doc.get("context", "")
    if not isinstance(value, str):
        raise DesignError("Design context must be text.")
    return value.strip()


def model_context(text):
    from itertools import count

    slots = count()

    def symbolic(match):
        word = match.group()
        return word if word.startswith("$") else f"<Q{next(slots)}>"

    return re.sub(
        r"\$[A-Za-z_][A-Za-z_0-9]*|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", symbolic, text
    )
