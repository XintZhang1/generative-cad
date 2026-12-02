"""Design intent provided by the operator before the first CAD command."""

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


CLAUSE_BOUNDARY = re.compile(r"[。；，!?！？;\n]|[.,](?!\d)|但是|而是|\bbut\b", re.I)


def unqualified_slide_tail(text, datum_names):
    boundary = CLAUSE_BOUNDARY.search(text)
    tail = text
    if boundary:
        tail = text[: boundary.start()]
        following = re.sub(
            r"^[\s,，;；]*(?:(?:but|however|但(?:是)?)\s*[,，]?\s*)?",
            "",
            text[boundary.end() :],
            flags=re.I,
        )
        if boundary.group() in (".", "。", "!", "！", "?", "？"):
            exception = r"(?:unless\b|except\b|除非)"
            if re.match(
                r"except\s+for\b[^,.;!?]+,\s*(?:inspect|check|measure|record|document)\b",
                following,
                re.I,
            ):
                exception = r"(?:unless\b|除非)"
        else:
            exception = r"(?:\b(?:unless|except|if|when|until|provided|only|once|after|without)\b|as long as|除非|仅在|如果|只有)"
        if re.match(exception, following, re.I):
            return False
    suffix = re.fullmatch(
        r"\s*(?:(?:or|and)\s+(?:move|translate|rotate|slide|adjust)\s*)*(?:at all\s*)?"
        r"(?:(?:along|on)\s+(?P<datum>[$@]?[a-z_][\w-]*(?:\s+[$@]?[a-z_][\w-]*)*?)\s*)?"
        r"(?:(?:during|before|while)\s+(?:(?:the|trial|initial|final)\s+)*"
        r"(?:fitting|installation|assembly|tightening|locking))?\s*",
        tail,
        re.I,
    )
    if suffix is None:
        return False
    datum = re.sub(
        r"^(?:the|a|an|this|that|its)\s+", "", (suffix["datum"] or "").casefold()
    )
    if not datum or datum in datum_names or re.fullmatch(r"[$@][\w-]+", datum):
        return True
    if re.fullmatch(
        r"(?:for|back|rear|in|out|up|down|left|right)wards?|(?:in|out)board|sideways|"
        r"(?:un)?locked|(?:dis)?engaged|released|loose|(?:un)?loaded|open|closed",
        datum.split()[-1],
    ):
        return False
    return not re.search(
        r"\b(?:(?!assembly\b)[a-z]+ly|if|unless|except|without|beyond|more|less|than|past|until|under|over|"
        r"within|by|above|below|during|before|after|when|while|with|at|for|provided|once|only|"
        r"and|or|far|farther|further|faster|slower|little|some|enough|up to|from|towards?|to|between|"
        r"half|quarter|mm|cm|m|(?:milli|centi)?met(?:er|re)s?|inches)\b",
        datum,
        re.I,
    )


def desired_motion(text, explicit="from_context", datum_names=()):
    if explicit in ("fixed", "slide", "unspecified"):
        return explicit, "declared"
    if explicit != "from_context":
        raise DesignError("Unknown assembly motion requirement")
    if not isinstance(datum_names, (list, tuple)) or any(
        not isinstance(n, str) or not n.strip() for n in datum_names
    ):
        raise DesignError("Mount datum names must be a list of nonempty labels")
    datums = {
        re.sub(r"^(?:the|a|an|this|that|its)\s+", "", n.strip().casefold())
        for n in datum_names
    }
    slide = r"(?:沿下管(?:连续)?(?:调节|调位|滑动)|连续调位|调位|滑动|\bcontinuous adjustment\b|\bslid(?:e|es|ing)\b|\badjust along\b)"
    fixed = r"(?:固定(?:孔位|定位|安装|孔距定位)|\bstationary\b|\bfixed(?: location)?\b|\bself[- ]locat\w*)"
    polarity = re.compile(
        r"(?P<negative>无需|不需要|不允许|禁止|不能|不可|不要|不必|不应|不(?=调位|滑动|固定)|"
        r"(?:\b(?:without|no|never|not|cannot)\b|n['’]t\b)(?:\s+(?:needs? to|ha(?:s|ve) to))?)|"
        r"(?P<affirmative>必须|需要|允许|可以|应当|\b(?:must|shall|should|will|can|needs? to|has to)\b)",
        re.I,
    )
    intents = set()
    for match in re.finditer(f"(?P<slide>{slide})|(?P<fixed>{fixed})", text, re.I):
        clause = CLAUSE_BOUNDARY.split(text[: match.start()])[-1]
        if re.search(r"是否|能否|要不要|待定|\bwhether\b", clause, re.I):
            continue
        governing = list(polarity.finditer(clause))
        if not governing or governing[-1].lastgroup == "affirmative":
            intents.add(match.lastgroup)
        elif match.lastgroup == "slide":
            if match.group().isascii() and not unqualified_slide_tail(
                text[match.end() :], datums
            ):
                continue
            between = re.sub(
                r"\b(?:ever|even(?:\s+slightly)?)\b",
                "",
                clause[governing[-1].end() :],
                flags=re.I,
            )
            if re.fullmatch(
                r"\s*(?:(?:be|remain|allow|permit|自由|再)\s*)?"
                r"(?:(?:move|slide|translate|rotate|adjust)\s+(?:or|and)\s+)*",
                between,
                re.I,
            ):
                intents.add("fixed")
    if len(intents) == 1:
        return intents.pop(), "local_intent_vocabulary"
    return (
        "unspecified",
        "conflicting_intents" if intents else "local_intent_vocabulary",
    )


def judge_mates(provider, mode, doc, explicit, rows):
    from cad_sequence import symbolic_view

    brief = model_context(text_context(doc))
    facts = {}
    for r in rows:
        if not r.get("native_verified"):
            continue
        program = symbolic_view({**doc, "history": [*doc["history"], *r["events"]]})
        facts[r["op"]] = {
            "profile": r["profile"],
            "motion_before_lock": "slide" if r["profile"] == "slots" else "fixed",
            "remaining_dof": r["pose_dof"],
            "mates": [c["op"] for c in r["constraints"]],
            "proposed_features": program["history"][len(doc["history"]) :],
            "symbol_relations": program["relations"],
        }
    answer = provider.generate(
        mode,
        "Act as a CAD assembly semantic reviewer. The measured candidate facts are authoritative. Evaluate what each proposal achieves for the supplied task. "
        "A product category alone does not specify joint mobility. Infer fixed or slide only with a verbatim supporting phrase from the brief, otherwise use unspecified. "
        "Return a JSON object with motion (fixed, slide or unspecified), quote, and ratings keyed by every supplied candidate ID. "
        "Each rating has priority (preferred, plausible or low) and a brief Chinese reason. Do not assign dimensions or claim structural certification.",
        {"brief": brief, "declared_motion": explicit, "candidates": facts},
    )
    motion = answer.get("motion")
    ratings = answer.get("ratings")
    if (
        motion not in ("fixed", "slide", "unspecified")
        or not isinstance(ratings, dict)
        or set(ratings) != set(facts)
    ):
        raise DesignError("Semantic judgement does not cover the verified candidates")
    for item in ratings.values():
        if (
            not isinstance(item, dict)
            or item.get("priority") not in ("preferred", "plausible", "low")
            or not isinstance(item.get("reason"), str)
        ):
            raise DesignError("Invalid candidate rating")
    quote = answer.get("quote")
    datums = doc.get("mount", {}).get("datum_names", ())
    if (
        not isinstance(quote, str)
        or not quote.strip()
        or quote not in brief
        or desired_motion(quote, datum_names=datums)[0] != motion
        or desired_motion(brief, datum_names=datums)[0] != motion
    ):
        motion = "unspecified"
    return motion, ratings


def initial_advice(text, mode="local", provider=None):
    if mode != "local":
        answer = provider.generate(
            mode,
            "Give up to three distinct, short Chinese next design decisions for the supplied product at the start of a CAD project. "
            'Describe the assembly interface or datum each decision establishes. Return JSON {"actions":["..."]}. Never assign dimensions or claim to have executed commands.',
            {"design_context": model_context(text)},
        )
        actions = answer.get("actions")
        if (
            not isinstance(actions, list)
            or not 1 <= len(actions) <= 3
            or any(not isinstance(s, str) or not s.strip() for s in actions)
        ):
            raise DesignError("Invalid initial design decisions")
        return actions
    if re.search(r"自行车|单车|bicycle|\bbike\b", text, re.I):
        choices = [
            "建立车架中面和前后轮轴基准",
            "选择轮组并定义轮轴的转动接口",
            "选择水壶架等附件并指定车架上的安装面",
        ]
        if bicycle_mount_focus(text):
            return [choices[2], *choices[:2]]
        return choices
    return [
        f"在任务「{text}」中选择当前要设计的部件",
        "指定它与相邻部件的接触面和运动关系",
    ]


def bicycle_mount_focus(text):
    return bool(re.search(r"水壶架|瓶架|bottle\s+cage", text, re.I))


def empty_for_mount_example(doc):
    return doc.get("units") == "m" and not any(
        doc.get(field)
        for field in (
            "history",
            "bindings",
            "relations",
            "quantities",
            "mount",
            "scene",
        )
    )
