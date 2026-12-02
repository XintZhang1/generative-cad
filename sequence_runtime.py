import json
from pathlib import Path

from cad_sequence import DIALECT, context, replay, symbolic_view
from deepseek_api import DeepSeek
from evidence import Evidence, ROOT
from history import DesignError
from sequence_model import SequencePolicy, STOP
from symbolic import NeedValues


def accept(doc, branch):
    event = branch["event"]
    return {
        **doc,
        "history": [*doc["history"], event],
        "result": event["id"],
        "relations": {**doc["relations"], **branch["relations"]},
        "bindings": {**doc["bindings"], **branch["bindings"]},
    }


class SequenceService:
    def __init__(self, evidence=None, policy=None, provider=None):
        self.evidence = evidence or Evidence()
        self.policy = policy
        self.provider = provider or DeepSeek()
        self.evidence.wake()

    def execute(self, doc, raw=None):
        try:
            return replay(doc)
        except NeedValues:
            raise
        except (DesignError, RuntimeError) as exc:
            key = self.evidence.record(doc, exc, raw)
            self.evidence.wake()
            exc.add_note("CAD incident " + key[:16])
            raise

    def recommend(self, current, mode="local", limit=3):
        if self.policy is None:
            self.policy = SequencePolicy()
        doc = current.document
        factors = self.evidence.factors()
        options = []
        for name, probability, branch in self.policy.options(current):
            scope = (
                DIALECT + ":" + context([*doc["history"], branch["event"]])
                if branch
                else None
            )
            prior = factors.get(scope, 1.0)
            options.append(
                {
                    "op": name,
                    "probability": probability,
                    "modelability": prior,
                    "score": probability * prior,
                    "candidate": branch,
                }
            )
        options.sort(key=lambda x: -x["score"])
        if mode != "local":
            self.assist(doc, options, mode)
        answer = []
        for option in options:
            branch = option["candidate"]
            if branch is None:
                option["status"] = "finish"
            else:
                missing = [n for n, v in branch["bindings"].items() if v is None]
                if missing:
                    option.update(status="needs_binding", unbound=missing)
                else:
                    proposed = accept(doc, branch)
                    try:
                        replay(proposed)
                    except NeedValues as exc:
                        option.update(status="needs_binding", unbound=exc.names)
                    except (DesignError, RuntimeError) as exc:
                        self.evidence.record(proposed, exc)
                        self.evidence.wake()
                        continue
                    else:
                        option["status"] = "executed"
            answer.append(option)
            if len(answer) >= limit:
                break
        return answer

    def assist(self, doc, options, mode):
        view, aliases = symbolic_view(doc, with_aliases=True)
        previous = {v: k for k, v in aliases.items()}
        shortlist = options[:6]
        symbols, choices = {}, {}
        for i, item in enumerate(shortlist):
            key = f"C{i}"
            branch = item["candidate"]
            slots = {
                f"N{j}": n for j, n in enumerate(branch["bindings"] if branch else [])
            }
            symbols[key] = slots
            choices[key] = {"op": item["op"], "new_symbols": list(slots)}
        answer = self.provider.generate(
            mode,
            'Use the symbolic CAD history to choose a feasible next operation. Return JSON {"choice":"C…","relations":{}}. '
            "Optional relations map new N slots to [equal|half|double|opposite, existing S slot]. "
            "Suggest relations only when supported by the history. Never assign metric values.",
            {"prefix": view, "choices": choices},
        )
        key = answer.get("choice")
        if key not in choices:
            raise DesignError("DeepSeek returned a choice outside the grammar.")
        selected = shortlist[int(key[1:])]
        branch = selected["candidate"]
        links = answer.get("relations", {})
        if not isinstance(links, dict):
            raise DesignError("Invalid symbolic relations.")
        for slot, expr in links.items():
            if (
                slot not in symbols[key]
                or not isinstance(expr, list)
                or len(expr) != 2
                or expr[0] not in ("equal", "half", "double", "opposite")
                or expr[1] not in previous
            ):
                raise DesignError(
                    "DeepSeek proposed an unbound or non-symbolic relation."
                )
            name = symbols[key][slot]
            branch["bindings"].pop(name)
            branch["relations"][name] = {"kind": expr[0], "args": [previous[expr[1]]]}
        # The provider chooses among the current version's admissible candidates.
        selected["adviser"] = mode
        selected["score"] += shortlist[0]["score"] * selected["modelability"]
        options.sort(key=lambda x: -x["score"])
        if mode == "teacher":
            from hashlib import sha256

            path = self.evidence.home / "teacher"
            path.mkdir(exist_ok=True)
            record = json.dumps(
                {
                    "version": self.evidence.version,
                    "prefix": view,
                    "choices": choices,
                    "label": answer,
                    "source": "DeepSeek-V4.1-Flash/max",
                },
                sort_keys=True,
            )
            (path / (sha256(record.encode()).hexdigest() + ".json")).write_text(
                record, encoding="utf8"
            )


def preview(shape, path, model_dir=None, size=240):
    import cadquery as cq
    import torch
    from command_lm import device_for_run
    from diffusion import Denoiser, sample
    from rendering import conditions, fit_camera, save_rgb, triangles

    if shape is None or not cq.Shape.cast(shape).Faces():
        return False
    model = Denoiser()
    model.load_state_dict(
        torch.load(
            (model_dir or ROOT / "models") / "diffusion.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.to(device_for_run()).eval()
    mesh = triangles(shape)
    buffer = conditions(mesh, fit_camera([mesh]), size)
    save_rgb(sample(model, buffer[None])[0], path)
    return True


def predict(doc, out, mode="local", horizon=3, service=None, raw=None):
    from kernel import write_step

    if not 1 <= horizon <= 32:
        raise ValueError("Choose 1 to 32 steps.")
    service = service or SequenceService()
    working = service.execute(doc, raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import tempfile

    # A run gets its own directory, so a pending branch cannot inherit an older STEP or PNG.
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    if working.shape is not None:
        write_step(working.shape, directory / "current.step")
        from local_topology import save

        save(working.shape, directory / "current.gcad", working.document)
    simplified = working.document
    (directory / "source.json").write_text(
        raw if raw is not None else json.dumps(doc, ensure_ascii=False), encoding="utf8"
    )
    (directory / "simplified.json").write_text(
        json.dumps(simplified, indent=2), encoding="utf8"
    )
    selected, first = [], None
    for i in range(horizon):
        options = service.recommend(working, mode if i == 0 else "local")
        first = options if first is None else first
        best = options[0]
        if best["op"] == STOP:
            stop = "finish"
            break
        selected.append(best)
        if best["status"] == "needs_binding":
            stop = "needs_binding"
            break
        working = service.execute(accept(working.document, best["candidate"]))
    else:
        stop = "horizon"
    if stop != "needs_binding" and working.shape is not None:
        write_step(working.shape, directory / "predicted.step")
        from local_topology import save

        save(working.shape, directory / "predicted.gcad", working.document)
        preview(working.shape, directory / "predicted.png")
    elif working.shape is not None:
        preview(working.shape, directory / "current.png")
    result = {
        "version": service.evidence.version,
        "directory": str(directory),
        "stop": stop,
        "recommendations": first,
        "rollout": selected,
        "volume_mm3": working.volume,
        "volume_m3": working.volume / 1000**3,
        "steps": len(simplified["history"]),
    }
    (directory / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    return result
