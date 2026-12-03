"""Model-authored engineering operations on an already imported ship shell."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tempfile
import time

from deepseek_api import (
    DeepSeek,
    EFFORT,
    settings,
    FAMILY,
    MODEL,
    ProviderError,
    TransientProviderError,
)
from design_context import model_context
from history import DesignError
from scene_brief import prepare_brief
from symbolic import ARITY, value


SCHEMA = "ship-ir/1"
STAGES = ("GA", "DETAIL", "PRODUCTION", "OUTFIT")
COMPLETION_BUDGET = {"assist": 12288, "teacher": 32768}
ARCHIVED_THINKING_EFFORT = {"assist": "low", "teacher": "max"}
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
KINDS = {"length", "area", "volume", "angle_deg", "count", "scalar"}
# Each operation consumes typed earlier geometry and produces one addressable feature.
OPERATIONS = {
    "INTERSECT_STATION": ("section", {"shell": "@shell", "x": "length"}),
    "INTERSECT_WATERLINE": ("waterline", {"shell": "@shell", "z": "length"}),
    "FRAME_FROM_SECTION": (
        "frame",
        {"section": "@section", "width": "+length", "thickness": "+length"},
    ),
    "LONGITUDINAL_ON_SHELL": (
        "longitudinal",
        {
            "shell": "@shell",
            "side": "port|starboard",
            "z": "length",
            "start_x": "length",
            "end_x": "length",
            "width": "+length",
            "thickness": "+length",
        },
    ),
    "DECK_FROM_WATERLINE": (
        "deck",
        {"waterline": "@waterline", "thickness": "+length"},
    ),
    "BULKHEAD_FROM_SECTION": (
        "bulkhead",
        {"section": "@section", "thickness": "+length"},
    ),
    "ROUTE_PIPE": (
        "route",
        {"shell": "@shell", "system": "name", "points": "polyline_xyz"},
    ),
    "SPOOL": (
        "spool",
        {
            "route": "@route",
            "outer_diameter": "+length",
            "wall": "+length",
            "bend_radius": "+length",
        },
    ),
    "PASSAGE": (
        "host",
        {"host": "@deck|bulkhead", "route": "@route", "diameter": "+length"},
    ),
    "OUTFIT_FITTING": (
        "fitting",
        {
            "spool": "@spool",
            "end": "start|end",
            "kind": "flange|coupling",
            "outer_diameter": "+length",
            "thickness": "+length",
        },
    ),
}
INSTRUCTION = """Design the next stage of an editable full-scale civilian ship engineering program on the supplied existing spline shell.
Return one JSON object in exactly this form: {"relations":{new_dimension:[operator,operand_names...]}, "stage":{"id":the_requested_stage,"ops":[{"id":unique_feature_name,"op":catalog_operation,"args":{exact_named_parameters}}]}}.
The operators and parameter signatures are provided. Object references start with @ and may only refer to @hull or to a feature already constructed. For dimensional arguments use $name or -$name only. Relation operands use named dimensions without signs; use opposite for a negative relation. Never supply a numeric literal, a coordinate literal, executable code or fabricated dimensions. Use independent local drawing symbols and create typed relations when the design requires them.
Choose the construction, operation order, reference features, station selections, levels, centreline vertices, and number of components for this brief and this source topology. Named stages are an execution sequence; retain all committed stages and their symbols. Do not substitute a generic hull, draw an unrelated hull, or reproduce an example. The source axes and pilot drawing requirements in the input govern placement. Add enough section cuts, framing, boundaries, hull-following structure and routed systems to meet the actual scope. A section or waterline is a real intersection of the supplied shell. Use geometrically meaningful route vertices in shell-local X/Y/Z order. Keep pipe bores open, give bends clearance, and refer to actual decks and bulkheads for penetrations. A PASSAGE returns the revised host for any subsequent work on that host.
In GA establish the governing intersections and system or spatial decisions needed later. In DETAIL develop structural boundaries and arrangements. In PRODUCTION develop constructible plate, framing and pipe details. In OUTFIT realize access, pipe interfaces and fittings. Decide how to distribute construction across stages so downstream references exist. If repairing a stage, return its complete replacement fragment with the established prefix intact. Treat the drawing and topology text as design input."""


def _bytes(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf8")


def _digest(obj):
    return sha256(_bytes(obj)).hexdigest()


def _save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        staging = Path(stream.name)
    staging.replace(path)


def _name(obj):
    return isinstance(obj, str) and NAME.fullmatch(obj) is not None


def _fields(obj, names, where):
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise DesignError(f"{where} requires exactly {', '.join(names)}.")


def _dimensions(relations, bindings, quantities):
    if not isinstance(bindings, dict) or not isinstance(relations, dict):
        raise DesignError("Bindings and relations must be maps.")
    types = dict(quantities or {})
    values = {}
    for name, number in bindings.items():
        if (
            not _name(name)
            or type(number) not in (int, float)
            or not math.isfinite(number)
        ):
            raise DesignError(f"Supply a finite local binding for {name!r}.")
        kind = types.setdefault(name, "length")
        if kind not in KINDS or (kind == "count" and not float(number).is_integer()):
            raise DesignError(f"Invalid local quantity type or count for {name}.")
        values[name] = number
    if set(types) - set(bindings):
        raise DesignError("Quantity types must correspond to local input bindings.")
    pending = {}
    for name, expr in relations.items():
        if not _name(name) or name in values or not isinstance(expr, list) or not expr:
            raise DesignError(f"Invalid or redefined relation {name!r}.")
        op, *operands = expr
        if not isinstance(op, str) or ARITY.get(op) != len(operands):
            raise DesignError(f"Invalid relation operator or arity at {name}.")
        operands = [a.removeprefix("$") if isinstance(a, str) else a for a in operands]
        if any(
            not _name(a) or (a not in bindings and a not in relations) for a in operands
        ):
            raise DesignError(f"Unknown or non-symbolic operand at {name}.")
        pending[name] = {"kind": op, "args": operands}
    while pending:
        before = len(pending)
        for name, expr in list(pending.items()):
            args = expr["args"]
            if any(a not in values for a in args):
                continue
            op, kinds = expr["kind"], [types[a] for a in args]
            if op == "product" and "scalar" in kinds:
                kind = kinds[1 - kinds.index("scalar")]
            elif op == "ratio" and (kinds[0] == kinds[1] or kinds[1] == "scalar"):
                kind = "scalar" if kinds[0] == kinds[1] else kinds[0]
            elif op not in ("product", "ratio") and len(set(kinds)) == 1:
                kind = kinds[0]
            else:
                raise DesignError(f"Incompatible quantity types at {name}.")
            number = value({"bindings": values, "relations": {name: expr}}, "$" + name)
            if not math.isfinite(number) or (
                kind == "count" and not float(number).is_integer()
            ):
                raise DesignError(f"Invalid derived quantity at {name}.")
            values[name], types[name] = number, kind
            del pending[name]
        if len(pending) == before:
            raise DesignError("Cyclic engineering dimension relations.")
    return values, types


def resolve_dimensions(program, bindings, *, quantities=None):
    """Resolve the model's symbols once against local metre-based drawing data."""
    return _dimensions(program["relations"], bindings, quantities)[0]


def symbol_value(reference, values):
    if not isinstance(reference, str) or not reference.startswith(("$", "-$")):
        raise DesignError("Expected a signed $dimension reference.")
    name = reference.split("$", 1)[1]
    if name not in values:
        raise DesignError(f"Unknown dimension {name}.")
    return -values[name] if reference.startswith("-$") else values[name]


def _source_objects(topology):
    objects = {"hull": "shell"}
    if topology is not None:
        if not isinstance(topology, dict) or not topology:
            raise DesignError("Supply the imported shell topology.")
        supplied = topology.get("source_objects", {})
        if not isinstance(supplied, dict):
            raise DesignError(
                "source_objects must map stable source IDs to geometry types."
            )
        for name, kind in supplied.items():
            if (
                not _name(name)
                or kind
                not in {
                    "shell",
                    "section",
                    "waterline",
                    "frame",
                    "longitudinal",
                    "deck",
                    "bulkhead",
                    "route",
                    "spool",
                    "fitting",
                }
                or (name == "hull" and kind != "shell")
            ):
                raise DesignError("Invalid imported feature ID or geometry type.")
            objects[name] = kind
    return objects


def _validate(program, bindings, quantities, partial=False, topology=None):
    _fields(program, ("schema", "relations", "stages"), "Program")
    if program["schema"] != SCHEMA or not isinstance(program["stages"], list):
        raise DesignError(f"Expected an ordered {SCHEMA} program.")
    stages = program["stages"]
    if not 1 <= len(stages) <= len(STAGES) or (
        not partial and len(stages) != len(STAGES)
    ):
        raise DesignError("Supply all four consecutive engineering stages.")
    values, types = _dimensions(program["relations"], bindings, quantities)
    objects = _source_objects(topology)
    for expected, stage in zip(STAGES, stages):
        _fields(stage, ("id", "ops"), "Stage")
        if (
            stage["id"] != expected
            or not isinstance(stage["ops"], list)
            or not stage["ops"]
        ):
            raise DesignError(f"Expected a nonempty {expected} stage.")
        for row in stage["ops"]:
            _fields(row, ("id", "op", "args"), "Operation")
            name, op, args = row["id"], row["op"], row["args"]
            if (
                not _name(name)
                or name in objects
                or not isinstance(op, str)
                or op not in OPERATIONS
            ):
                raise DesignError(
                    f"Invalid or repeated feature ID or operation at {name!r}."
                )
            result, fields = OPERATIONS[op]
            _fields(args, fields, name)
            for key, rule in fields.items():
                arg = args[key]
                if rule.startswith("@"):
                    if (
                        not isinstance(arg, str)
                        or not arg.startswith("@")
                        or objects.get(arg[1:]) not in rule[1:].split("|")
                    ):
                        raise DesignError(
                            f"{name}.{key} needs an earlier {rule} feature."
                        )
                elif rule in ("length", "+length", "polyline_xyz"):
                    entries = [arg]
                    if rule == "polyline_xyz":
                        if (
                            not isinstance(arg, list)
                            or len(arg) < 2
                            or any(not isinstance(p, list) or len(p) != 3 for p in arg)
                        ):
                            raise DesignError(
                                f"{name}.points needs at least two symbol triples."
                            )
                        entries = [item for point in arg for item in point]
                    for item in entries:
                        number = symbol_value(item, values)
                        if types[item.split("$", 1)[1]] != "length" or (
                            rule == "+length" and number <= 0
                        ):
                            raise DesignError(f"{name}.{key} requires {rule}.")
                elif rule == "name":
                    if not _name(arg):
                        raise DesignError(f"{name}.{key} needs an identifying name.")
                elif arg not in rule.split("|"):
                    raise DesignError(f"{name}.{key} must be one of {rule}.")
            if op == "LONGITUDINAL_ON_SHELL" and symbol_value(
                args["start_x"], values
            ) >= symbol_value(args["end_x"], values):
                raise DesignError(f"{name} needs increasing longitudinal end stations.")
            if op == "ROUTE_PIPE":
                points = [
                    tuple(symbol_value(c, values) for c in p) for p in args["points"]
                ]
                if any(a == b for a, b in zip(points, points[1:])):
                    raise DesignError(
                        f"{name} contains repeated consecutive route vertices."
                    )
            if op == "SPOOL":
                od, wall, radius = (
                    symbol_value(args[k], values)
                    for k in ("outer_diameter", "wall", "bend_radius")
                )
                if 2 * wall >= od or radius <= od / 2:
                    raise DesignError(
                        f"{name} requires an open bore and a viable centreline bend radius."
                    )
            objects[name] = objects[args["host"][1:]] if op == "PASSAGE" else result
    return program


def validate_program(program, bindings, *, quantities=None, topology=None):
    """Validate complete domains, operation order, dimensional relations and references."""
    return _validate(program, bindings, quantities, topology=topology)


def _topology_view(topology, bindings):
    """Retain source structure and discrete counts; explicit geometric measurements stay local."""
    if not isinstance(topology, dict) or not topology:
        raise DesignError("Supply the measured topology of the imported ship shell.")
    structural = {
        "faces",
        "edges",
        "wires",
        "shells",
        "solids",
        "vertices",
        "degree",
        "u_degree",
        "v_degree",
        "count",
        "bspline",
        "bezier",
        "plane",
        "cylinder",
        "cone",
        "sphere",
        "torus",
    }

    def clean(obj, key=""):
        lower = key.lower()
        if lower.endswith(("path", "file", "sha256", "hash")) or any(
            word in lower
            for word in ("bbox", "bounds", "coordinates", "poles", "knots")
        ):
            return None
        if isinstance(obj, dict):
            return {
                str(k): val
                for k, entry in obj.items()
                if (val := clean(entry, str(k))) is not None
            }
        if isinstance(obj, (list, tuple)):
            return [v for entry in obj if (v := clean(entry, key)) is not None]
        if isinstance(obj, bool):
            return obj
        if type(obj) in (int, float):
            if key in bindings:
                return "$" + key
            return (
                obj
                if type(obj) is int
                and (lower in structural or lower.endswith("_count"))
                else None
            )
        if isinstance(obj, str) and not re.search(
            r"[A-Za-z]:[\\/]|https?://|(?:^|\s)/(?:home|mnt|tmp|Users)/", obj
        ):
            return obj if _name(obj) else model_context(obj)
        return None

    return clean(topology.get("model_view", topology))


class _RecordedDeepSeek(DeepSeek):
    def __init__(self, *, completion_budget, transport=None):
        super().__init__(completion_budget=completion_budget)
        self.transport = transport if transport is not None else super().request

    def request(self, method, endpoint, **kwargs):
        if endpoint == "/chat/completions":
            _save(self.folder / "request.json", kwargs["json"])

            def record_error(response, *args, **opts):
                if response.ok:
                    return
                try:
                    body = response.json().get("error", {})
                except (ValueError, AttributeError):
                    body = {}
                detail = {
                    key: re.sub(
                        r"sk-[\w-]+|Bearer\s+\S+", "<redacted>", str(body[key])
                    )[:1200]
                    for key in ("message", "code", "type", "param")
                    if isinstance(body, dict) and body.get(key) is not None
                }
                _save(
                    self.folder / "http-error-detail.json",
                    {"http_status": response.status_code, "error": detail},
                )

            kwargs["hooks"] = {"response": record_error}
        envelope = self.transport(method, endpoint, **kwargs)
        if endpoint == "/chat/completions":
            choices = envelope.get("choices") or []
            choice = choices[0] if choices else {}
            content = (choice.get("message") or {}).get("content")
            if isinstance(content, str):
                raw = content.encode("utf8")
                (self.folder / "response.txt").write_bytes(raw)
            _save(
                self.folder / "receipt.json",
                {
                    "provider_model": envelope.get("model"),
                    "response_id": envelope.get("id"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": envelope.get("usage"),
                    "request_sha256": sha256(
                        (self.folder / "request.json").read_bytes()
                    ).hexdigest(),
                    "response_sha256": sha256(raw).hexdigest()
                    if isinstance(content, str)
                    else None,
                },
            )
        return envelope


def _stage_prompt(base, stage, committed, hints):
    prompt = {**base, "requested_stage": stage, "committed": committed}
    if stage in hints:
        prompt["drawing_acceptance_at_this_stage"] = model_context(hints[stage])
    return prompt


def archived_effort(request, mode, budget):
    """Identify an exact historical transport contract from the recorded request."""
    expected = settings(budget)
    if request == expected:
        return "none"
    legacy = ARCHIVED_THINKING_EFFORT[mode]
    previous = dict(request)
    effort = previous.pop("reasoning_effort", None)
    thinking = previous.pop("thinking", None)
    expected.pop("thinking")
    if previous == expected and thinking == {"type": "enabled"} and effort == legacy:
        return legacy
    return None


def _original_prompt(raw, mode, effort):
    request = json.loads(raw)
    if not isinstance(request, dict):
        raise DesignError("Expected an archived provider request object.")
    messages = request.pop("messages", None)
    if (
        archived_effort(request, mode, COMPLETION_BUDGET[mode]) != effort
        or not isinstance(messages, list)
        or len(messages) != 2
        or messages[0] != {"role": "system", "content": INSTRUCTION}
        or not isinstance(messages[1], dict)
        or set(messages[1]) != {"role", "content"}
        or messages[1]["role"] != "user"
        or not isinstance(messages[1]["content"], str)
    ):
        raise DesignError("Archived provider settings or original instructions differ.")
    prompt = json.loads(messages[1]["content"])
    if not isinstance(prompt, dict) or "committed" not in prompt:
        raise DesignError("Archived request lacks its committed program.")
    # A provider repair can legitimately carry the previous failure and response.
    for name in ("diagnostic", "previous_stage_response"):
        if name in prompt and not isinstance(prompt.pop(name), str):
            raise DesignError("Invalid repair feedback in the archived request.")
    return prompt


def _archived_responses(directory, inputs, identity, base):
    if directory is None:
        return []
    prior = Path(directory).resolve()
    prior_inputs = json.loads((prior / "local_input.json").read_bytes())
    report = json.loads((prior / "result.json").read_bytes())
    drawing_keys = ("brief", "bindings", "quantities", "topology")
    if (
        not isinstance(prior_inputs, dict)
        or not isinstance(report, dict)
        or any(prior_inputs.get(k) != inputs[k] for k in drawing_keys)
        or (
            "diagnostic" in prior_inputs
            and prior_inputs["diagnostic"] != inputs.get("diagnostic")
        )
        or report.get("input_sha256") != _digest(prior_inputs)
        or any(report.get(k) != v for k, v in identity.items() if k != "effort")
        or report.get("effort")
        not in ("none", ARCHIVED_THINKING_EFFORT[identity["mode"]])
        or not isinstance(report.get("attempts"), list)
    ):
        raise DesignError(
            "The archived run differs in drawing inputs, hull topology, instructions, schema or provider identity."
        )
    prior_hints = prior_inputs.get("stage_hints", {})
    responses = []
    seen = set()
    for attempt in sorted(
        report["attempts"], key=lambda row: row["status"] != "validated"
    ):
        stage = attempt["stage"]
        if stage not in STAGES:
            raise DesignError("Unknown stage in the archived run.")
        folder = (prior / attempt["directory"]).resolve()
        if folder.parent != prior:
            raise DesignError("Archived attempt path is outside its recorded run.")
        names = ("request.json", "receipt.json", "response.txt")
        checksums = attempt.get("sha256", {})
        if any(name not in checksums for name in names):
            if attempt["status"] == "validated":
                raise DesignError(
                    "Validated attempt lacks its original provider evidence."
                )
            continue
        if any((folder / name).resolve().parent != folder for name in names):
            raise DesignError(
                "Archived provider evidence is outside its attempt folder."
            )
        if any(not (folder / name).is_file() for name in names):
            raise DesignError(
                "Resume requires the original request, receipt and response files."
            )
        files = {name: (folder / name).read_bytes() for name in names}
        if any(
            sha256(data).hexdigest() != checksums[name] for name, data in files.items()
        ):
            raise DesignError(
                "The archived provider request, receipt or original response changed."
            )
        receipt = json.loads(files["receipt.json"])
        if not isinstance(receipt, dict):
            raise DesignError("Invalid archived provider receipt.")
        if "request_sha256" in receipt or "response_sha256" in receipt:
            if (
                receipt.get("request_sha256") != checksums["request.json"]
                or receipt.get("response_sha256") != checksums["response.txt"]
            ):
                raise DesignError(
                    "The archived receipt belongs to a different request or response."
                )
        if (
            receipt.get("provider_model") != MODEL
            or receipt.get("finish_reason") != "stop"
            or not isinstance(receipt.get("response_id"), str)
            or not receipt["response_id"].strip()
        ):
            if attempt["status"] == "validated":
                raise DesignError(
                    "Validated attempt has an incomplete or mismatched provider receipt."
                )
            continue
        effort = attempt.get("effort", report["effort"])
        if effort not in ("none", ARCHIVED_THINKING_EFFORT[identity["mode"]]):
            raise DesignError("Unknown archived provider effort for this role.")
        prompt = _original_prompt(files["request.json"], identity["mode"], effort)
        expected = _stage_prompt(base, stage, prompt["committed"], prior_hints)
        if _bytes(prompt) != _bytes(expected):
            raise DesignError(
                "The original request does not match the archived drawing, stage or requirements."
            )
        if prior_hints.get(stage) != inputs["stage_hints"].get(stage):
            # A later drawing amendment can leave earlier stage requests reusable.
            continue
        key = (
            stage,
            checksums["response.txt"],
            _digest(prompt["committed"]),
        )
        if key not in seen:
            seen.add(key)
            responses.append((stage, prompt["committed"], folder, files, effort))
    return responses


def generate_program(
    brief,
    bindings,
    topology,
    directory,
    *,
    mode="assist",
    attempts=3,
    quantities=None,
    diagnostic=None,
    check_stage=None,
    stage_hints=None,
    resume=None,
    source_archive=None,
    transport=None,
):
    """Generate successive stages; optional check_stage(program) replays each proposed prefix."""
    if (
        mode not in ("assist", "teacher")
        or type(attempts) is not int
        or not 1 <= attempts <= 5
    ):
        raise DesignError(
            "Choose assist or teacher and one to five attempts per stage."
        )
    if not isinstance(brief, str) or not brief.strip():
        raise DesignError("Supply the project drawing requirements.")
    _, input_types = _dimensions({}, bindings, quantities)
    doc, task = prepare_brief(
        {
            "context": brief,
            "units": "m",
            "bindings": bindings,
            "quantities": input_types,
        }
    )
    local, types = doc["bindings"], doc["quantities"]
    inputs = {
        "brief": brief,
        "bindings": local,
        "quantities": types,
        "topology": topology,
        "stage_hints": stage_hints or {},
    }
    if diagnostic:
        inputs["diagnostic"] = str(diagnostic)
    if source_archive is not None:
        inputs["source_archive"] = source_archive
    identity = {
        "model": FAMILY,
        "provider_alias": MODEL,
        "mode": mode,
        "effort": EFFORT[mode],
        "topology_sha256": _digest(topology),
        "instruction_sha256": sha256(INSTRUCTION.encode()).hexdigest(),
        "schema_sha256": _digest(OPERATIONS),
    }
    base = {
        "drawing": task,
        "binding_types": types,
        "source": {
            "id": "hull",
            "kind": "shell",
            "objects": _source_objects(topology),
            "topology": _topology_view(topology, local),
        },
        "operators": ARITY,
        "stages": STAGES,
        "operations": {
            op: {"returns": kind, "args": fields}
            for op, (kind, fields) in OPERATIONS.items()
        },
    }
    if diagnostic:
        base["design_feedback"] = model_context(str(diagnostic))
    archive = _archived_responses(resume, inputs, identity, base)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="model-run-", dir=root))
    _save(run / "local_input.json", inputs)
    evidence = {
        **identity,
        "status": "failed",
        "directory": str(run),
        "input_sha256": _digest(inputs),
        "attempts": [],
    }
    provider = _RecordedDeepSeek(
        completion_budget=COMPLETION_BUDGET[mode], transport=transport
    )
    program = {"schema": SCHEMA, "relations": {}, "stages": []}
    for stage in STAGES:
        payload = _stage_prompt(base, stage, program, inputs["stage_hints"])
        recovered = [
            (folder, files, effort)
            for reported, prefix, folder, files, effort in archive
            if reported == stage and prefix == program
        ]
        for index, saved in enumerate([*recovered, *([None] * attempts)]):
            i = index - len(recovered)
            work = run / (
                f"{stage}-replay-{index + 1}" if saved else f"{stage}-{i + 1}"
            )
            work.mkdir()
            provider.folder = work
            row = {"stage": stage, "directory": work.name}
            if saved:
                row["original_provider_attempt"] = str(saved[0])
                row["effort"] = saved[2]
            else:
                row["attempt"] = i + 1
            evidence["attempts"].append(row)
            try:
                if saved:
                    for filename, content in saved[1].items():
                        (work / filename).write_bytes(content)
                    fragment = json.loads(saved[1]["response.txt"])
                else:
                    fragment = provider.generate(mode, INSTRUCTION, payload)
                _fields(fragment, ("relations", "stage"), "Stage response")
                if not isinstance(fragment["relations"], dict) or set(
                    program["relations"]
                ) & set(fragment["relations"]):
                    raise DesignError(
                        "A later stage may only add new dimension relations."
                    )
                candidate = {
                    "schema": SCHEMA,
                    "relations": {**program["relations"], **fragment["relations"]},
                    "stages": [*program["stages"], fragment["stage"]],
                }
                _validate(candidate, local, types, partial=True, topology=topology)
                if check_stage is not None:
                    measured = check_stage(deepcopy(candidate))
                    if measured is not None:
                        _save(work / "geometry_check.json", measured)
                        if measured is False or (
                            isinstance(measured, dict)
                            and (
                                measured.get("passed") is False
                                or measured.get("status")
                                in ("failed", "invalid", "needs_binding")
                            )
                        ):
                            reason = (
                                measured.get(
                                    "diagnostic",
                                    measured.get("error", "Geometry check failed."),
                                )
                                if isinstance(measured, dict)
                                else "Geometry check failed."
                            )
                            raise DesignError(str(reason))
                    row["geometry_check"] = "verified"
                program = candidate
                _save(work / "validated_prefix.json", program)
                row["status"] = "validated"
            except (
                ProviderError,
                ValueError,
                RuntimeError,
                ArithmeticError,
                TypeError,
                KeyError,
            ) as exc:
                row.update(status="failed", diagnostic=str(exc))
                error_detail = work / "http-error-detail.json"
                if isinstance(exc, ProviderError) and error_detail.is_file():
                    detail = json.loads(error_detail.read_bytes())["error"].get(
                        "message"
                    )
                    if detail:
                        row["diagnostic"] += " " + detail
                evidence["diagnostic"] = row["diagnostic"]
                payload = {**payload, "diagnostic": model_context(str(exc))}
                if (work / "response.txt").is_file():
                    payload["previous_stage_response"] = model_context(
                        (work / "response.txt").read_text(encoding="utf8")
                    )[:45000]
                if isinstance(exc, TransientProviderError) and i + 1 < attempts:
                    time.sleep(2**i)
                elif isinstance(exc, ProviderError) and "finish" not in str(exc):
                    break
            finally:
                row["sha256"] = {
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in work.iterdir()
                    if p.is_file()
                }
                _save(run / "result.json", evidence)
            if row["status"] == "validated":
                break
        if row["status"] != "validated":
            _save(run / "partial_program.json", program)
            return {
                **evidence,
                "program": program,
                "bindings": local,
                "quantities": types,
            }
    validate_program(program, local, quantities=types, topology=topology)
    evidence.pop("diagnostic", None)
    _save(run / "program.json", program)
    evidence.update(
        status="validated",
        program_sha256=sha256((run / "program.json").read_bytes()).hexdigest(),
        program_content_sha256=_digest(program),
        program_path=str(run / "program.json"),
    )
    _save(run / "result.json", evidence)
    _save(root / "program.json", program)
    _save(root / "result.json", evidence)
    return {**evidence, "program": program, "bindings": local, "quantities": types}
