"""Verify that accepted raw provider replies reconstruct the delivered CAD program."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from deepseek_api import FAMILY, MODEL
from naval_program import STAGES, _digest


def read_program_files(directory):
    return {
        name: (Path(directory) / name).read_bytes()
        for name in ("program.json", "local_input.json", "result.json")
    }


def verify(directory, program_files=None):
    run = Path(directory).resolve()
    if program_files is None:
        program_files = read_program_files(run)
    ledger = json.loads(program_files["result.json"])
    if (
        ledger["status"] != "validated"
        or ledger["model"] != FAMILY
        or ledger["provider_alias"] != MODEL
    ):
        raise ValueError(
            "The ledger does not identify a complete run on the selected DeepSeek family."
        )
    data = program_files["program.json"]
    program = json.loads(data)
    inputs = json.loads(program_files["local_input.json"])
    if _digest(inputs) != ledger["input_sha256"]:
        raise ValueError("Drawing inputs differ from the provider run ledger")
    if sha256(data).hexdigest() != ledger["program_sha256"]:
        raise ValueError("Delivered program bytes differ from the ledger")
    assembled = {"schema": program["schema"], "relations": {}, "stages": []}
    accepted = []
    for row in ledger["attempts"]:
        if row["status"] != "validated":
            continue
        folder = (run / row["directory"]).resolve()
        if folder.parent != run:
            raise ValueError("Attempt directory outside model run")
        evidence = {}
        for name in ("request.json", "response.txt", "receipt.json"):
            path = (folder / name).resolve()
            if path.parent != folder:
                raise ValueError("Provider artifact outside its declared attempt")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != row["sha256"][name]:
                raise ValueError(f"Altered {name} in {folder.name}")
            evidence[name] = json.loads(raw)
        req, reply, receipt = (
            evidence[k] for k in ("request.json", "response.txt", "receipt.json")
        )
        prompt = json.loads(req["messages"][1]["content"])
        if (
            req["model"] != MODEL
            or receipt["provider_model"] != MODEL
            or not receipt.get("response_id")
            or receipt["finish_reason"] != "stop"
            or prompt["committed"] != assembled
            or prompt["requested_stage"] != row["stage"]
            or reply["stage"]["id"] != row["stage"]
        ):
            raise ValueError(
                f"Unmatched request, reply, model identity or program prefix in {folder.name}"
            )
        if set(assembled["relations"]) & set(reply["relations"]):
            raise ValueError("Later reply overrides an accepted relation")
        assembled["relations"].update(reply["relations"])
        assembled["stages"].append(reply["stage"])
        accepted.append(
            dict(
                stage=row["stage"],
                ops=len(reply["stage"]["ops"]),
                model=receipt["provider_model"],
                receipt=receipt["response_id"],
                hashes={k: row["sha256"][k] for k in evidence},
                reused_provider_reply=bool(row.get("original_provider_attempt")),
            )
        )
    if [r["stage"] for r in accepted] != list(STAGES) or assembled != program:
        raise ValueError(
            "The original stage replies do not reconstruct the delivered program"
        )
    return dict(
        model=ledger["model"],
        program_sha256=ledger["program_sha256"],
        raw_replies_reconstruct_program=True,
        stages=accepted,
        relations=assembled["relations"],
        drawing_bindings=len(inputs["bindings"]),
        scope="Local ledger and raw replies. The drawing specifies engineering requirements and dimension values. CAD operators, standard parts and acceptance are supplied by the application. Local hashes do not constitute external provider attestation.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        report["model"],
        sum(s["ops"] for s in report["stages"]),
        "operations reconstructed",
    )
