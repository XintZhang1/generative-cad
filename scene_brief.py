"""Bind explicit lengths in a design brief locally and send named symbols to the model."""

from copy import deepcopy
from decimal import Decimal, DecimalException
from hashlib import sha256
from math import isfinite
import re

from design_context import model_context
from history import DesignError


# Decimal powers convert to document metres before the native CAD unit conversion.
METRIC_UNITS = {
    unit: power
    for power, names in (
        (-9, "nm 纳米"),
        (-6, "um µm μm 微米"),
        (-3, "mm millimeter millimeters millimetre millimetres 毫米 公厘"),
        (-2, "cm centimeter centimeters centimetre centimetres 厘米 公分"),
        (-1, "dm decimeter decimeters decimetre decimetres 分米"),
        (0, "m meter meters metre metres 米 公尺"),
        (3, "km kilometer kilometers kilometre kilometres 千米 公里"),
    )
    for unit in names.split()
}
UNIT_PATTERN = "|".join(sorted(METRIC_UNITS, key=len, reverse=True))
LENGTH = re.compile(
    r"(?<![A-Za-z_0-9.])(?<![0-9],)"
    r"(?P<number>[+\-−]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|"
    r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+\-−]?[0-9]+)?)\s*"
    rf"(?P<unit>{UNIT_PATTERN})(?![A-Za-z_0-9²³]|\s*(?:[/^]|每(?:秒|分|小时)))",
    re.IGNORECASE,
)
ROLE_NAMES = {
    "长": "length",
    "长度": "length",
    "宽": "width",
    "宽度": "width",
    "高": "height",
    "高度": "height",
    "厚": "thickness",
    "厚度": "thickness",
    "深": "depth",
    "深度": "depth",
    "半径": "radius",
    "直径": "diameter",
    "间距": "spacing",
    "间隙": "gap",
    "偏移": "offset",
}
CHINESE_ROLES = "|".join(sorted(ROLE_NAMES, key=len, reverse=True))
ROLE = re.compile(
    rf"(?P<label>(?<![A-Za-z_0-9$])\$?[A-Za-z_][A-Za-z_0-9]*|{CHINESE_ROLES})\s*"
    r"(?:(?:is|of)\b|约为|[为是约])?\s*(?P<assignment>[=：:])?\s*$",
    re.IGNORECASE,
)


def dimension_role(prefix, declared):
    match = ROLE.search(prefix)
    if not match:
        return None, False
    label = match["label"]
    if label in ROLE_NAMES:
        return ROLE_NAMES[label], False
    name = label.removeprefix("$")
    named = label.startswith("$") or bool(match["assignment"]) or "_" in name
    if named or name in declared:
        return name, named
    if name.lower() in ROLE_NAMES.values():
        return name.lower(), False
    return None, False


def prepare_brief(doc):
    """Return an editable document copy and the corresponding value-free model brief."""
    out = deepcopy(doc)
    context = out.get("context", "")
    if not isinstance(context, str):
        raise DesignError("Design context must be text.")
    measurements = list(LENGTH.finditer(context))
    if not measurements:
        return out, model_context(context)
    units = out.get("units", "m")
    if units not in ("m", "mm"):
        raise DesignError("Choose metres or millimetres for linear parameters.")
    bindings = out.setdefault("bindings", {})
    quantities = out.setdefault("quantities", {})
    relations = out.get("relations", {})
    declared = set(bindings) | set(quantities) | set(relations)
    reserved = declared.copy()
    # Retain a binding the operator edited when continuing from the same brief.
    digest = sha256(context.encode("utf8")).hexdigest()
    provenance = out.get("brief_dimensions", {})
    prior = ()
    if isinstance(provenance, dict) and provenance.get("context_sha256") == digest:
        prior = provenance.get("symbols", ())
        if not isinstance(prior, list) or len(prior) != len(measurements):
            prior = ()
    used, pieces, named_mentions = [], [], {}
    end = 0
    for index, match in enumerate(measurements):
        prefix = context[end : match.start()]
        raw = match["number"].replace("−", "-").replace(",", "")
        power = METRIC_UNITS[match["unit"].lower()] + (3 if units == "mm" else 0)
        try:
            supplied = Decimal(raw)
            number = float(supplied.scaleb(power))
        except DecimalException as exc:
            raise DesignError(
                "The described length is outside the numeric range."
            ) from exc
        if not isfinite(number) or (number == 0 and supplied != 0):
            raise DesignError("The described length is outside the numeric range.")
        label, named = dimension_role(prefix, declared)
        previous = prior[index] if prior else None
        if (
            isinstance(previous, str)
            and quantities.get(previous) == "length"
            and (previous in bindings or previous in relations)
        ):
            name = previous
        elif named and (label, number) in named_mentions:
            name = named_mentions[label, number]
        elif (
            label in declared
            and label not in used
            and label not in relations
            and (bindings.get(label) is None or bindings[label] == number)
            and quantities.get(label, "length") == "length"
        ):
            name = label
            if bindings.get(name) is None:
                bindings[name] = number
        else:
            base = label or "brief_length"
            name, suffix = base, 2
            while name in reserved:
                name = f"{base}_{suffix}"
                suffix += 1
            bindings[name] = number
        reserved.add(name)
        quantities[name] = "length"
        if named:
            named_mentions[label, number] = name
        used.append(name)
        pieces.extend((prefix, "$" + name))
        end = match.end()
    pieces.append(context[end:])
    out["brief_dimensions"] = {"context_sha256": digest, "symbols": used}
    return out, model_context("".join(pieces))
