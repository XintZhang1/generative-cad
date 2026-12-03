"""Experimental local decision provider. The codec only renames references and serializes actions."""

from copy import deepcopy
import json
import re
from time import perf_counter

import torch

from deepseek_api import ProviderError, ProviderTurn
from environment_trace import encode
from workflow_decoder import WorkflowDecoder
from workflow_runtime import END, START, UNKNOWN


def clauses(text):
    return [
        m.group().strip()
        for m in re.finditer(r"[^.!?;。；！？]+[.!?;。；！？]?", text)
        if m.group().strip()
    ]


def state_from(messages):
    state, feedback = {}, []
    for message in messages:
        if message["role"] != "user":
            continue
        row = json.loads(message["content"])
        if row["event"] == "snapshot":
            state = deepcopy(row["state"])
            feedback = []
        patch = row.get("delta", {})
        state.update(deepcopy(patch.get("set", {})))
        for k, v in patch.get("append", {}).items():
            state[k] = [*state.get(k, []), *v]
        for k in patch.get("remove", []):
            state.pop(k, None)
        if row["event"] in {"accepted", "designer_edit", "rejected"}:
            feedback = []
        if row["event"] in {"check_failed", "inspection", "last_feedback", "rejected"}:
            feedback.append(row.get("prior", row))
    return state, feedback


def projection(state, feedback):
    task = clauses(state["task"])
    context = ["TASK"]
    for i, part in enumerate(task):
        context += [
            "P" + str(i),
            *["w." + x for x in re.findall(r"[a-z]+|[\u3400-\u9fff]", part.lower())],
        ]
    refs = {}

    def ref(alias, name):
        refs[alias] = name
        return alias

    context.append("KERNEL")
    if "routes" in state:
        context.append("PASSAGE")
        for i, (role, route) in enumerate(
            sorted(state["routes"].items(), key=lambda x: x[1]["ref"])
        ):
            context += [
                role,
                ref("R" + str(i), route["ref"]),
                ref("D" + str(i), route["outer_diameter"]),
                "metal"
                if state["kernel"]["material_at_route"][route["ref"]]
                else "open",
            ]
        context += [ref("H", state["host"]), ref("A", state["allowance"]), "HISTORY"]
        reverse = {v: k for k, v in refs.items()}
        for event in state["history"]:
            context.extend(reverse.get(t, t) for t in event)
    else:
        context.append("CAD")
        for i, name in enumerate(sorted(state["symbols"])):
            context += [ref("Q" + str(i), name), state["symbols"][name]["state"]]
        reverse = {v: k for k, v in refs.items()}
        bore = state.get("through_bore", {})
        dim = bore.get("diameter", "").lstrip("$")
        context += [
            "BORE",
            reverse.get(dim, "unknown"),
            bore.get("status", "unknown"),
            "TRACTION",
            state.get("cae", {}).get("status", "unknown"),
            "HISTORY",
        ]
        for i, event in enumerate(state["history"]):
            context += [ref("B" + str(i), event["id"]), event["op"]]
        reverse = {v: k for k, v in refs.items()}
        context += ["ACTIVE", reverse.get(state.get("active"), "none")]
    for row in feedback[-2:]:
        check = row.get("check", {})
        context += [
            "FEEDBACK",
            row.get("event", "unknown"),
            check.get("code", "unknown"),
        ]
        if check.get("allowed"):
            context.extend(["ELIGIBLE", *[reverse.get(t, t) for t in check["allowed"]]])
        attempted = row.get("attempted", {})
        context.extend(
            reverse.get(t, t) for t in attempted.get("tokens", []) if isinstance(t, str)
        )
        if "receiver" in attempted:
            context += ["RECEIVER", reverse.get(attempted["receiver"], "unknown")]
    return context, refs, task


def materialize(tokens, state, refs, task):
    if tokens == ["FINISH"]:
        return {"kind": "finish"}
    if tokens == ["ASK"]:
        return {
            "kind": "ask",
            "question": "请确认当前阶段的工单、绑定或尚未满足的验收条件。",
        }
    if tokens and tokens[0] == "HOLE" and len(tokens) == 3:
        receiver, dim = [refs.get(x, x) for x in tokens[1:]]
        name = "generated_bore"
        ids = {e["id"] for e in state["history"] if isinstance(e, dict)}
        while name in ids:
            name += "_"
        return {"kind": "cad", "step": [name, receiver, "hole", ["$" + dim]]}
    if tokens and tokens[0] == "REVISE_HOLE" and len(tokens) == 3:
        return {
            "kind": "revise",
            "feature": refs.get(tokens[1], tokens[1]),
            "args": ["$" + refs.get(tokens[2], tokens[2])],
        }
    action = {"kind": "passage", "tokens": [refs.get(t, t) for t in tokens]}
    if (
        tokens[:1] == ["OP.locate_crossing"]
        and len(tokens) == 4
        and re.fullmatch(r"P\d+", tokens[-1])
    ):
        i = int(tokens[-1][1:])
        action["tokens"].pop()
        if i < len(task):
            action["intent"] = {"route": action["tokens"][1], "basis": task[i]}
    return action


class LocalTraceDecoder:
    family = "local-cad-trace-decoder"

    def __init__(self, checkpoint, device=None, *, use_feedback=True):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["format"] != "cad-trace-decoder/1":
            raise ValueError("Expected a CAD environment-trace decoder checkpoint.")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.words = data["vocab"]
        self.lookup = {w: i for i, w in enumerate(self.words)}
        self.model = WorkflowDecoder(len(self.words), **data["architecture"])
        self.model.load_state_dict(data["weights"])
        self.model.to(self.device).eval()
        self.use_feedback = use_feedback

    @torch.inference_mode()
    def generate_turn(self, mode, messages):
        start = perf_counter()
        state, history = state_from(messages)
        if "routes" not in state and not state.get("through_bore", {}).get("diameter"):
            raise ProviderError(
                "The local experiment supports passage and declared through-bore work orders."
            )
        context, refs, task = projection(state, history if self.use_feedback else [])
        prefix = [self.lookup.get(w, self.lookup[UNKNOWN]) for w in [*context, START]]
        if len(prefix) + 8 > self.model.context:
            raise ProviderError("Local decoder context exhausted.")
        x = torch.tensor([prefix], device=self.device)
        output = []
        for _ in range(8):
            scores = self.model(x)
            token = int(scores[0, -1].argmax())
            if self.words[token] == END:
                break
            output.append(self.words[token])
            x = torch.cat([x, x.new_tensor([[token]])], dim=1)
        else:
            raise ProviderError("The local decoder did not terminate the action.")
        action = materialize(output, state, refs, task)
        return ProviderTurn(
            action,
            encode(action),
            {
                "model": self.family,
                "device": str(self.device),
                "elapsed_s": perf_counter() - start,
                "generated_tokens": output,
            },
        )
