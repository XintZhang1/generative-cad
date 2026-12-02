"""Import CAD programs by parsing syntax, without executing dataset Python."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from cad_sequence import DIALECT, CONSTRUCT, WORKPLANE, SKETCH, canonical, symbolic_view

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data" / "zero-to-cad"
DATASET = "ADSKAILab/Zero-To-CAD-1m"
REVISION = "09dbd1805a5e73a2757f380b93042b8089cd4f3f"


def parse_program(source):
    tape = {
        "dialect": DIALECT,
        "units": "mm",
        "relations": {},
        "bindings": {},
        "history": [],
    }
    names, refs, modules = {}, set(), set()

    def bind(n):
        idx = "P" + str(len(tape["bindings"]))
        tape["bindings"][idx] = n
        return "$" + idx

    def expression(node):
        if isinstance(node, ast.Constant):
            return bind(node.value) if type(node.value) in (float, int) else node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            return [expression(n) for n in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            arg = expression(node.operand)
            if isinstance(arg, str) and arg.startswith("$"):
                if isinstance(node.op, ast.UAdd):
                    return arg
                kind, args = "opposite", [arg]
            else:
                raise ValueError("Unary operand")
        elif isinstance(node, ast.BinOp):
            kind = {
                ast.Add: "sum",
                ast.Sub: "difference",
                ast.Mult: "product",
                ast.Div: "ratio",
            }.get(type(node.op))
            args = [expression(node.left), expression(node.right)]
            if kind is None or not all(
                isinstance(a, str) and a.startswith("$") for a in args
            ):
                raise ValueError("Unsupported arithmetic")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            op, parent = node.func.attr, node.func.value
            step = {}
            if (
                isinstance(parent, ast.Name)
                and parent.id in modules
                and op in CONSTRUCT
            ):
                pass
            elif op in WORKPLANE | SKETCH:
                receiver = expression(parent)
                if not isinstance(receiver, str) or receiver not in refs:
                    raise ValueError("Unknown receiver")
                step["on"] = receiver[1:]
            else:
                raise ValueError("Unsupported call")
            step["args"] = [expression(arg) for arg in node.args]
            if node.keywords:
                if any(kw.arg is None for kw in node.keywords):
                    raise ValueError("Unpacked arguments")
                step["kwargs"] = {kw.arg: expression(kw.value) for kw in node.keywords}
            name = "F" + str(len(tape["history"]))
            tape["history"].append({"id": name, "op": op, **step})
            refs.add("@" + name)
            return "@" + name
        else:
            raise ValueError("Unsupported expression")
        sym = "R" + str(len(tape["relations"]))
        tape["relations"][sym] = {"kind": kind, "args": [a[1:] for a in args]}
        return "$" + sym

    selected = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import) and all(
            x.name in ("cadquery", "math") for x in node.names
        ):
            modules.update(
                x.asname or x.name for x in node.names if x.name == "cadquery"
            )
        elif isinstance(node, ast.Assign) and all(
            isinstance(x, ast.Name) for x in node.targets
        ):
            val = expression(node.value)
            if any(x.id in modules for x in node.targets):
                raise ValueError("CadQuery import aliases cannot be reassigned")
            names.update({x.id: val for x in node.targets})
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id in (
                "show_object",
                "show",
            ):
                if len(call.args) != 1:
                    raise ValueError("Ambiguous display selection")
                output = expression(call.args[0])
                if (
                    not isinstance(output, str)
                    or output not in refs
                    or (selected and selected != output)
                ):
                    raise ValueError("Ambiguous display selection")
                selected = output
                continue
            expression(call)
        else:
            raise ValueError("Unsupported statement")
    if not tape["history"] or not modules:
        raise ValueError("Empty CAD program")
    final = selected or names.get("result")
    if isinstance(final, str) and final in refs:
        tape["result"] = final[1:]
    return canonical(tape)


def fetch_shard(job):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    split, path = job
    fs = HfFileSystem()
    with fs.open(
        f"datasets/{DATASET}@{REVISION}/{path}", "rb", block_size=256 * 1024
    ) as source:
        rows = (
            pq.ParquetFile(source).read(columns=["uuid", "cadquery_file"]).to_pylist()
        )
    counts, kept = Counter(), []
    for row in rows:
        try:
            doc = parse_program(bytes(row["cadquery_file"]).decode("utf8"))
            if len(doc["history"]) < 2:
                raise ValueError("Short history")
            key = sha256(
                json.dumps(symbolic_view(doc), sort_keys=True).encode()
            ).hexdigest()
            kept.append(
                {"id": row["uuid"], "split": split, "signature": key, "document": doc}
            )
        except (ValueError, SyntaxError, TypeError, KeyError) as exc:
            counts[str(exc)[:100]] += 1
    return kept, counts


def fetch(shards, out):
    from huggingface_hub import HfApi

    paths = sorted(
        HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    )
    jobs = []
    for split in ("test", "val", "train"):
        subset = [
            p
            for p in paths
            if p.startswith(
                (f"data/{split}/", f"data/{'validation' if split == 'val' else split}/")
            )
            and p.endswith(".parquet")
        ]
        if not subset:
            raise ValueError(f"Missing official split {split}")
        jobs += [(split, p) for p in subset[:shards]]
    out.mkdir(parents=True, exist_ok=True)
    counts, unique, splits = Counter(), set(), Counter()
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        (out / "cases.tmp").open("w", encoding="utf8") as file,
    ):
        for kept, excluded in pool.map(fetch_shard, jobs):
            counts.update(excluded)
            for row in kept:
                if row["signature"] in unique:
                    counts["duplicate"] += 1
                    continue
                unique.add(row["signature"])
                splits[row["split"]] += 1
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
    (out / "cases.tmp").replace(out / "cases.jsonl")
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "shards": jobs,
        "accepted": dict(splits),
        "excluded": dict(counts),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(
        json.dumps({"accepted": splits, "excluded": sum(counts.values())}), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards", type=int, default=2, help="number of shards per official split"
    )
    parser.add_argument("--out", type=Path, default=CORPUS)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("shards must be positive")
    fetch(args.shards, args.out)
