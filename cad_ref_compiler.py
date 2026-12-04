"""Static reference checking for the three registered symbolic workflow frames."""

from collections import defaultdict
import re


SYM = r"S[0-9]+"
ROLE = r"ROLE\.[A-Za-z_][A-Za-z_0-9]*"
ROUTE = rf"ROUTE {ROLE} ({SYM}) OUTER_DIAMETER ({SYM}) ((?:CROSSES {SYM} )*)END_ROUTE"
HOST = rf"HOST {ROLE} ({SYM})"
PASSAGE = re.compile(rf"(?:{ROUTE} )+(?:{HOST} )+DIAMETRAL_ALLOWANCE ({SYM}|UNBOUND)")
MOUNT_ROLES = {
    "COMP.shoe": "component",
    "COMP.mount": "component",
    "DATUM.seat": "plane",
    "DATUM.normal": "normal",
    "DATUM.travel": "axis",
    "DATUM.key": "axis",
    "DATUM.neighbour_axis": "axis",
}
REGION_ROLES = {
    f"REGION.{r}": "region"
    for r in ("inlet", "outlet", "support", "seat", "partner", "fastener", "adjacent")
}
MOUNT_SUFFIX = r"FIT\.(?:clearance|interference) INTERFACE\.keyed_linear_guide DOF\.(?:FREE|PLANAR|AXIAL|FIXED)"
CAE_SUFFIX = rf"PAIR\.(?:contact|gap_unresolved) ({SYM}) ({SYM})"

# A slot is either an operand type or an explicit set of DSL keywords.
SCHEMAS = {
    "passage": {
        "OP.inspect_route": ("route", "host"),
        "OP.locate_crossing": ("route", "host"),
        "OP.cut_passage": ("host", "route"),
        "OP.derive_bore": (("REL.sum",), "length", "length"),
        "OP.needs_binding": (("ROLE.clearance",),),
    },
    "mount_carriage": {
        "OP.mate_plane": ("component", "plane", "normal"),
        "OP.align_guide": ("component", "component", "axis"),
        "OP.lock_travel": ("component", "axis"),
        "OP.check_travel": ("component", "axis"),
        "OP.unlock_travel": ("component", "axis"),
        "OP.review_fit": ("component", "component"),
    },
    "prepare_analysis_regions": {
        "OP.name_load_region": ("region",),
        "OP.name_support_region": ("region",),
        "OP.bind_contact": (("CONTACT.sliding", "CONTACT.bonded"), "region", "region"),
        "OP.inspect_gap": ("region", "region"),
    },
}


def diagnostic(status, code, slot=None, actual=None, allowed=()):
    choices = sorted(allowed)
    feedback = ["DIAG." + code]
    if slot is not None:
        feedback.append("SLOT." + str(slot))
    if actual is not None:
        feedback.extend(["ACTUAL", actual])
    if choices:
        feedback.extend(["ELIGIBLE", *choices])
    return dict(
        status=status,
        code=code,
        slot=slot,
        actual=actual,
        allowed=choices,
        feedback=feedback,
    )


class ReferenceCompiler:
    """Compile the current observation once. The task domain selects the ABI, not the preferred object.

    Set complete=False for truncated/partial telemetry, even if it ends on a row boundary.
    An unrecognized observation frame abstains from hard reference masks.
    """

    def __init__(self, context, *, complete=True, bore_rule=False):
        self.schema = {}
        self.types = defaultdict(set)
        self.crossings = {}
        self.outer_diameters = {}
        self.allowance = None
        # Only set for a declared OD-plus-diametral-allowance design contract.
        self.bore_rule = bore_rule
        self.committed_crossing = None
        self.complete = False
        if (
            not isinstance(context, (list, tuple))
            or len(context) < 4
            or context[0] != "TASK"
        ):
            return
        if not all(
            isinstance(t, str) and t and not any(ch.isspace() for ch in t)
            for t in context
        ):
            return
        if context.count("KERNEL") != 1 or context.count("HISTORY") != 1:
            return
        domain = context[1]
        if domain not in SCHEMAS:
            return
        start, end = context.index("KERNEL"), context.index("HISTORY")
        self.schema = {**SCHEMAS[domain], "OP.FINISH": ()}
        if start >= end or not complete:
            return
        kernel = context[start + 1 : end]
        if domain == "passage":
            self.complete = self._passage(" ".join(kernel))
        elif domain == "mount_carriage":
            self.complete = self._typed_pairs(kernel, MOUNT_ROLES, MOUNT_SUFFIX)
        else:
            self.complete = self._typed_pairs(kernel, REGION_ROLES, CAE_SUFFIX)
        if self.complete and domain == "passage":
            # The narrow passage executor stores one active route/host pair. Only use
            # a binding from an unambiguous, complete sequence of committed events.
            history = context[end + 1 :]
            events = []
            for token in history:
                if token == "EVENT":
                    events.append([])
                elif events:
                    events[-1].append(token)
                else:
                    return
            if all(
                e and e[0] in self.schema and len(e) == len(self.schema[e[0]]) + 1
                for e in events
            ):
                bindings = []
                for event in events:
                    if event[0] == "OP.FINISH":
                        bindings.clear()
                    elif event[0] == "OP.locate_crossing":
                        bindings.append(tuple(event[1:]))
                if len(bindings) == 1 and bindings[0][1] in self.crossings.get(
                    bindings[0][0], ()
                ):
                    self.committed_crossing = bindings[0]

    def _passage(self, text):
        if not PASSAGE.fullmatch(text):
            return False
        for reference, diameter, crossings in re.findall(ROUTE, text):
            if reference in self.crossings:
                return False
            self.types["route"].add(reference)
            self.types["length"].add(diameter)
            self.outer_diameters[reference] = diameter
            self.crossings[reference] = set(crossings.split()[1::2])
        self.types["host"].update(re.findall(HOST, text))
        allowance = text.rsplit(" ", 1)[-1]
        if allowance != "UNBOUND":
            self.allowance = allowance
            self.types["length"].add(allowance)
        return len(set.union(*self.types.values())) == sum(
            map(len, self.types.values())
        ) and all(hosts <= self.types["host"] for hosts in self.crossings.values())

    def _typed_pairs(self, kernel, roles, suffix):
        # This checked ABI exports each typed datum/region once; truncated banks or
        # alias collisions need further evidence before an absence can exclude a ref.
        size = 2 * len(roles)
        pairs = list(zip(kernel[:size:2], kernel[1:size:2]))
        if {role for role, _ in pairs} != set(roles) or not re.fullmatch(
            suffix, " ".join(kernel[size:])
        ):
            return False
        symbols = {ref for _, ref in pairs}
        if len(symbols) != len(roles) or not all(
            re.fullmatch(SYM, ref) for ref in symbols
        ):
            return False
        if roles is REGION_ROLES and not set(kernel[-2:]) <= symbols:
            return False
        for role, ref in pairs:
            self.types[roles[role]].add(ref)
        return True

    def _slot(self, prefix):
        op = prefix[0] if prefix else ""
        args = self.schema.get(op, ())
        idx = len(prefix) - 1
        if not 0 <= idx < len(args):
            return None, None
        kind = args[idx]
        if isinstance(kind, tuple):
            return frozenset(kind), "LITERAL"
        if not self.complete:
            return None, None
        possible = self.types[kind]
        if op == "OP.derive_bore" and self.bore_rule:
            diameters = (
                {self.outer_diameters[self.committed_crossing[0]]}
                if self.committed_crossing
                else set(self.outer_diameters.values())
            )
            if self.allowance is None:
                legal = set()
            elif idx == 1:
                legal = diameters | {self.allowance}
            else:
                legal = diameters.copy() if prefix[-1] == self.allowance else set()
                if prefix[-1] in diameters:
                    legal.add(self.allowance)
            return frozenset(legal), "BORE_DEPENDENCY"
        if op == "OP.locate_crossing":
            if idx == 0:
                return frozenset(r for r in possible if self.crossings[r]), "CROSSING"
            return frozenset(self.crossings.get(prefix[1], ())), "CROSSING"
        if op == "OP.cut_passage":
            if self.committed_crossing:
                return frozenset(
                    [self.committed_crossing[1 - idx]]
                ), "COMMITTED_CROSSING"
            if idx == 0:
                return frozenset(
                    host for hosts in self.crossings.values() for host in hosts
                ), "CROSSING"
            return frozenset(
                r for r in possible if prefix[1] in self.crossings[r]
            ), "CROSSING"
        if (
            op in ("OP.align_guide", "OP.review_fit", "OP.inspect_gap")
            and idx == 1
            or op == "OP.bind_contact"
            and idx == 2
        ):
            return frozenset(possible - {prefix[-1]}), "DISTINCT_REFERENCES"
        return frozenset(possible), "OPERAND_TYPE"

    def allowed(self, prefix):
        """Next operand/literal allowlist, or None when this compiler supplies no mask."""
        return self._slot(prefix)[0]

    def check(self, packet):
        if not isinstance(packet, dict) or packet.get("ended") is not True:
            return diagnostic("reject", "UNTERMINATED")
        tokens = packet.get("tokens")
        if (
            not isinstance(tokens, (list, tuple))
            or not tokens
            or not all(isinstance(t, str) and t for t in tokens)
        ):
            return diagnostic("reject", "MALFORMED")
        op = tokens[0]
        if op not in self.schema:
            return diagnostic("unknown", "OUT_OF_SCOPE", 0, op)
        args = self.schema[op]
        if len(tokens) != 1 + len(args):
            return diagnostic("reject", "ARITY")
        for i, token in enumerate(tokens[1:], 1):
            allowed, cause = self._slot(tokens[:i])
            if isinstance(args[i - 1], str) and not re.fullmatch(SYM, token):
                return diagnostic("reject", "REFERENCE_SYNTAX", i, token, allowed or ())
            if allowed is not None and token not in allowed:
                kind = args[i - 1]
                if isinstance(kind, str):
                    if not any(token in refs for refs in self.types.values()):
                        cause = "UNBOUND_SYMBOL"
                    elif token not in self.types[kind]:
                        cause = "OPERAND_TYPE"
                return diagnostic("reject", cause, i, token, allowed)
        if not self.complete:
            return diagnostic("unknown", "INCOMPLETE_OBSERVATION")
        return diagnostic("ok", "STATICALLY_ADMISSIBLE")
