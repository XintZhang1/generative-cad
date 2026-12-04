"""Bind explicit lengths and counts locally and send named symbols to the model."""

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
    "数量": "count",
    "个数": "count",
    "总数": "count",
    "数目": "count",
}
CHINESE_ROLES = "|".join(sorted(ROLE_NAMES, key=len, reverse=True))
ROLE = re.compile(
    rf"(?P<label>(?<![A-Za-z_0-9$])\$?[A-Za-z_][A-Za-z_0-9]*|{CHINESE_ROLES})\s*"
    r"(?:(?:is|of)\b|约为|[为是约])?\s*(?P<assignment>[=：:])?\s*$",
    re.IGNORECASE,
)
EN_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
CN_DIGITS = {c: n for n, c in enumerate("零一二三四五六七八九")}
CN_DIGITS.update({"〇": 0, "两": 2})
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
COUNT_TOKEN = re.compile(
    r"(?<![A-Za-z_0-9.$])(?<![0-9],)"
    rf"(?:[0-9]{{1,3}}(?:,[0-9]{{3}})+|[0-9]+|[零〇一二两三四五六七八九十百千万亿]+|"
    rf"(?:{'|'.join(EN_TENS)})(?:[ -](?:{'|'.join(EN_SMALL[1:10])}))?|"
    rf"{'|'.join(EN_SMALL)})(?![A-Za-z_0-9]|[.,][0-9])",
    re.IGNORECASE,
)
COUNTED_OBJECT = re.compile(
    r"\s*(?:[个只件枚根条块片组对套排列颗处座辆艘架台支圈级层段间孔齿])|"
    r"\s+(?:(?:evenly spaced|equally spaced|mounting|threaded|round|circular)\s+)*"
    r"(?:holes?|pins?|slots?|bolts?|screws?|ribs?|wheels?|spokes?|edges?|sides?|"
    r"teeth|tooth|vertices|rows?|columns?|layers?|segments?|points?|parts?|pieces?|"
    r"instances?|items?|copies|copy|times)\b",
    re.IGNORECASE,
)
RANGE_WORDS = {"-", "–", "—", "~", "～", "至", "到", "或", "分之", "/", "÷", "to", "or"}


def count_value(text):
    if text[0].isascii():
        if text[0].isdigit():
            return int(text.replace(",", ""))
        words = text.lower().replace("-", " ").split()
        if words[0] in EN_SMALL:
            return EN_SMALL.index(words[0])
        tens = 10 * (2 + EN_TENS.index(words[0]))
        return tens + (EN_SMALL.index(words[1]) if len(words) == 2 else 0)
    total, digit, last_unit = 0, None, 10000
    for char in text:
        if char in CN_DIGITS:
            if digit not in (None, 0):
                return None
            digit = CN_DIGITS[char]
        else:
            unit = CN_UNITS.get(char)
            if not unit or unit >= last_unit or (digit is None and unit != 10):
                return None
            total += (1 if digit is None else digit) * unit
            digit, last_unit = None, unit
    return total + (digit or 0)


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


def measurements(context, units, declared_types, *, legacy_counts=False):
    items = []
    for match in LENGTH.finditer(context):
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
        items.append((match.start(), match.end(), "length", number))
    tokens = list(COUNT_TOKEN.finditer(context))
    uncertain = set()
    for left, right in zip(tokens, tokens[1:]):
        if context[left.end() : right.start()].strip().lower() in RANGE_WORDS:
            uncertain.update((left.start(), right.start()))
    for match in tokens:
        before = context[: match.start()]
        if legacy_counts:
            if before.endswith(("+", "-", "−")):
                continue
        else:
            bullet = re.search(r"(?:^|\n)[ \t]*[-+][ \t]+$", before)
            if match.start() in uncertain or (
                not bullet and before.rstrip().endswith(("第", "+", "-", "−"))
            ):
                continue
            if match.group() == "零" and context.startswith("件", match.end()):
                continue
        label, _ = dimension_role(before, declared_types)
        if not (
            COUNTED_OBJECT.match(context, match.end())
            or (label and label.casefold() in {"count", "quantity"})
            or (label and label.lower().endswith("_count"))
            or declared_types.get(label) == "count"
        ):
            continue
        if any(start <= match.start() < end for start, end, _, _ in items):
            continue
        number = count_value(match.group())
        if number is not None:
            items.append((match.start(), match.end(), "count", number))
    return sorted(items)


def prepare_brief(doc):
    """Return an editable document copy and the corresponding value-free model brief."""
    out = deepcopy(doc)
    context = out.get("context", "")
    if not isinstance(context, str):
        raise DesignError("Design context must be text.")
    units = out.get("units", "m")
    if units not in ("m", "mm"):
        raise DesignError("Choose metres or millimetres for linear parameters.")
    items = measurements(context, units, out.get("quantities", {}))
    if not items:
        return out, model_context(context)
    bindings = out.setdefault("bindings", {})
    quantities = out.setdefault("quantities", {})
    relations = out.get("relations", {})
    declared = set(bindings) | set(quantities) | set(relations)
    reserved = declared.copy()
    # Retain a binding the operator edited when continuing from the same brief.
    digest = sha256(context.encode("utf8")).hexdigest()
    provenance = out.get("brief_dimensions", {})
    prior = {}
    if isinstance(provenance, dict) and provenance.get("context_sha256") == digest:
        names = provenance.get("symbols", [])
        spans = provenance.get("spans")
        if isinstance(names, list):
            if isinstance(spans, list) and len(spans) == len(names):
                prior = {
                    tuple(s): n
                    for s, n in zip(spans, names)
                    if isinstance(s, list)
                    and len(s) == 2
                    and all(type(v) is int for v in s)
                }
            else:
                lengths = [i for i in items if i[2] == "length"]
                historical = measurements(
                    context, units, quantities, legacy_counts=True
                )
                for candidates in (lengths, historical, items):
                    if len(candidates) == len(names) and all(
                        isinstance(n, str) and quantities.get(n) == m[2]
                        for n, m in zip(names, candidates)
                    ):
                        prior = {m[:2]: n for m, n in zip(candidates, names)}
                        break
    used, pieces, named_mentions = [], [], {}
    end = 0
    for start, stop, kind, number in items:
        prefix = context[end:start]
        label, named = dimension_role(prefix, declared)
        mention = (label, kind, number)
        previous = prior.get((start, stop))
        if (
            isinstance(previous, str)
            and quantities.get(previous) == kind
            and (previous in bindings or previous in relations)
        ):
            name = previous
        elif named and mention in named_mentions:
            name = named_mentions[mention]
        elif (
            label in declared
            and label not in used
            and label not in relations
            and (bindings.get(label) is None or bindings[label] == number)
            and quantities.get(label, kind) == kind
        ):
            name = label
            if bindings.get(name) is None:
                bindings[name] = number
        else:
            base = label or ("brief_length" if kind == "length" else "count")
            name, suffix = base, 2
            while name in reserved:
                name = f"{base}_{suffix}"
                suffix += 1
            bindings[name] = number
        reserved.add(name)
        quantities[name] = kind
        if named:
            named_mentions[mention] = name
        used.append(name)
        pieces.extend((prefix, "$" + name))
        end = stop
    pieces.append(context[end:])
    out["brief_dimensions"] = {
        "context_sha256": digest,
        "symbols": used,
        "spans": [list(m[:2]) for m in items],
    }
    return out, model_context("".join(pieces))
