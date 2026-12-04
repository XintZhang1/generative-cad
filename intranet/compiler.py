"""Compile symbolic instructions at the boundary to a metric solid modeller."""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

GEOMETRY_M = 1e-8
TOPOLOGY_M = 1e-5
WORLD_M = 500.0
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
SIGNATURES = {
    "box": ["x", "y", "z", "length", "width", "height"],
    "cylinder": ["x", "y", "z", "radius", "height"],
    "cone": ["x", "y", "z", "bottom_radius", "top_radius", "height"],
    "cut": ["@target", "@tool"], "fuse": ["@left", "@right"], "common": ["@left", "@right"],
    "derive": ["add|sub|neg|half|twice", "$length", "$length if binary"],
}


class Rejection(ValueError):
    def __init__(self, code, detail=""):
        super().__init__(code + (" " + str(detail) if detail else ""))
        self.code = code
        self.detail = str(detail)


def name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise Rejection("INVALID_NAME", str(value)[:70])
    return value


def length(value):
    if type(value) not in (float, int):
        raise Rejection("NONFINITE_LENGTH")
    try:
        number = float(value)
    except OverflowError:
        raise Rejection("NONFINITE_LENGTH") from None
    if not math.isfinite(number):
        raise Rejection("NONFINITE_LENGTH")
    return number


def reference(token, table, prefix):
    if not isinstance(token, str) or not token.startswith(prefix) or token[1:] not in table:
        raise Rejection("UNKNOWN_SYMBOL" if prefix == "$" else "UNKNOWN_BODY", str(token)[:90])
    return table[token[1:]]


def derive(args, values):
    if not args or not isinstance(args[0], str):
        raise Rejection("INVALID_RELATION")
    op, *terms = args
    n = 2 if op in ("add", "sub") else 1
    if op not in ("add", "sub", "half", "twice", "neg") or len(terms) != n:
        raise Rejection("INVALID_RELATION", op)
    a = reference(terms[0], values, "$")
    if op == "add":
        return a + reference(terms[1], values, "$")
    if op == "sub":
        return a - reference(terms[1], values, "$")
    return {"half": a / 2, "twice": a * 2, "neg": -a}[op]


@dataclass(frozen=True)
class NativeOperation:
    """Site-supplied compiler for one additional single-solid construction."""
    parameters: tuple
    lower: Callable


@dataclass
class Program:
    symbols: dict
    bodies: dict = field(default_factory=dict)
    commands: list = field(default_factory=list)
    operations: dict = field(default_factory=dict)

    @classmethod
    def start(cls, bindings, relations, operations=None):
        p = cls({name(k): length(v) for k, v in bindings.items()}, operations=dict(operations or {}))
        for k, op in p.operations.items():
            if name(k) in SIGNATURES or not isinstance(op, NativeOperation) or not callable(op.lower):
                raise ValueError("Invalid site operation registration")
            if any(not isinstance(p, str) or not p.startswith(("$", "@")) for p in op.parameters):
                raise ValueError("Expected symbolic length or solid parameters")
        for rel in relations:
            if rel.get("op") != "derive":
                raise Rejection("EXPECTED_RELATION")
            p.append(rel)
        return p

    def copy(self):
        return Program(self.symbols.copy(), self.bodies.copy(), self.commands.copy(), self.operations)

    def append(self, step):
        if not isinstance(step, dict) or set(step) != {"id", "op", "args"}:
            raise Rejection("INVALID_INSTRUCTION", "expected id, op, args")
        target = name(step["id"])
        if target in self.symbols or target in self.bodies:
            raise Rejection("DUPLICATE_ID", target)
        op, args = step["op"], step["args"]
        if not isinstance(op, str) or (op not in SIGNATURES and op not in self.operations) or not isinstance(args, list):
            raise Rejection("UNSUPPORTED_INSTRUCTION", str(op)[:70])
        if op == "derive":
            self.symbols[target] = length(derive(args, self.symbols))
            return
        extension = self.operations.get(op)
        signature = extension.parameters if extension else SIGNATURES[op]
        if len(args) != len(signature):
            raise Rejection("ARGUMENT_COUNT", op)
        if extension:
            terms = [reference(arg, self.symbols if param.startswith("$") else self.bodies, param[0])
                     for arg, param in zip(args, signature, strict=True)]
            command = extension.lower(*terms)
            if not isinstance(command, tuple) or not command or not isinstance(command[0], str):
                raise Rejection("INVALID_NATIVE_COMMAND", op)
        elif op in ("fuse", "cut", "common"):
            a, b = (reference(arg, self.bodies, "@") for arg in args)
            command = (op, a, b, GEOMETRY_M)
        else:
            params = [reference(arg, self.symbols, "$") for arg in args]
            x, y, z, *size = params
            if op == "cone":
                r, t, h = size
                if min(r, t) < 0 or max(r, t) < GEOMETRY_M or h < GEOMETRY_M:
                    raise Rejection("DEGENERATE_PRIMITIVE", target)
                radius = max(r, t)
            elif min(size) < GEOMETRY_M:
                raise Rejection("DEGENERATE_PRIMITIVE", target)
            if op == "box":
                dx, dy, h = size
                bounds = (x, x+dx, y, y+dy, z, z+h)
            else:
                if op == "cylinder":
                    radius, h = size
                bounds = (x-radius, x+radius, y-radius, y+radius, z, z+h)
            if max(map(abs, bounds)) > WORLD_M:
                raise Rejection("WORLD_RANGE", target)
            command = (op, *params)
        self.bodies[target] = len(self.commands)
        self.commands.append(command)
