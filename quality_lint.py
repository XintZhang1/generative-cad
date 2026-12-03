import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RULEBOOK = "quality/experience.json"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def issues(source, filename, rules):
    if not filename.endswith(".py"):
        return []
    try:
        tree = ast.parse(source, filename)
    except SyntaxError as exc:
        return [("syntax", exc.lineno, str(exc.msg))]
    imported = set()
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                local = a.asname or a.name.split(".")[0]
                imported.add(local)
                aliases[local] = (
                    n.module + "." if isinstance(n, ast.ImportFrom) and n.module else ""
                ) + a.name
    found = []
    for n in ast.walk(tree):
        for rule in rules:
            if rule.get("files") and filename not in rule["files"]:
                continue
            match = False
            if rule["check"] == "deepseek_non_thinking" and isinstance(n, ast.Dict):
                fields = {
                    k.value: v
                    for k, v in zip(n.keys, n.values)
                    if isinstance(k, ast.Constant)
                }
                setting = fields.get("thinking")
                match = "reasoning_effort" in fields or (
                    isinstance(setting, ast.Dict)
                    and any(
                        isinstance(k, ast.Constant)
                        and k.value == "type"
                        and isinstance(v, ast.Constant)
                        and v.value != "disabled"
                        for k, v in zip(setting.keys, setting.values)
                    )
                )
            if rule["check"] == "archived_policy_import" and isinstance(
                n, (ast.Import, ast.ImportFrom)
            ):
                names = (
                    [n.module]
                    if isinstance(n, ast.ImportFrom)
                    else [alias.name for alias in n.names]
                )
                match = bool(set(names).intersection(rule["values"]))
            if rule["check"] == "rejected_statement" and isinstance(n, ast.stmt):
                match = fingerprint(n) == rule["digest"]
            if rule["check"] == "call" and isinstance(n, ast.Call):
                name = ast.unparse(n.func).split(".")
                full = ".".join([aliases.get(name[0], name[0]), *name[1:]])
                match = full in rule["values"]
            if (
                rule["check"] == "foreign_write"
                and isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
            ):
                parts = ast.unparse(n.func.value).split(".")
                root = aliases.get(parts[0])
                mutator = n.func.attr in {
                    "update",
                    "clear",
                    "append",
                    "extend",
                    "insert",
                    "pop",
                    "remove",
                    "setdefault",
                    "__setitem__",
                    "__delitem__",
                }
                bootstrap = (
                    root == "sys"
                    and parts[1:] == ["path"]
                    and filename
                    in {"quality_gate.py", "legacy_gate.py", "replay_witness.py"}
                )
                match = bool(root and mutator and not bootstrap)
            if (
                rule["check"] == "foreign_write"
                and isinstance(n, (ast.Attribute, ast.Subscript))
                and isinstance(n.ctx, (ast.Store, ast.Del))
            ):
                root = n
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                match = isinstance(root, ast.Name) and root.id in imported
            if (
                rule["check"] == "literal_in_function"
                and isinstance(n, ast.FunctionDef)
                and n.name == rule["function"]
            ):
                match = any(
                    isinstance(p, ast.Constant)
                    and type(p.value) in (int, float)
                    and p.value in rule["values"]
                    for p in ast.walk(n)
                )
            if match:
                found.append((rule["id"], n.lineno, rule["reason"]))
    return found


def scan(root, staged=False):
    def read(path):
        return (
            git(root, "show", ":" + path).decode("utf-8-sig")
            if staged
            else (root / path).read_text(encoding="utf-8-sig")
        )

    rules = json.loads(read(RULEBOOK))
    learned = (
        git(root, "ls-files", "-z", "--", "quality/learned/*.json").decode().split("\0")
    )
    for path in filter(None, learned):
        rules.append(json.loads(read(path)))
    for file in memory(root).glob("*.json"):
        rules.append(json.loads(file.read_text(encoding="utf8")))
    names = git(root, "ls-files", "-z", "--", "*.py").decode().split("\0")
    found = []
    for file in filter(None, names):
        for code, line, reason in issues(read(file), file, rules):
            found.append(f"{file}:{line} [{code}] {reason}")
    return found


def fingerprint(node):
    return sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def memory(root):
    common = Path(
        git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
        .decode()
        .strip()
    )
    return common / "cad-experience"


def learn(root, base, head, findings, allowed):
    location = re.compile(r"(?<![\w./])([A-Za-z_]\w*\.py):(\d+)\b")
    saved = []
    for finding in findings:
        loc = location.search(finding)
        if not loc or loc[1] not in allowed:
            continue
        file = loc[1]
        line = int(loc[2])
        existed = (
            git(root, "ls-tree", "-z", "--name-only", base, "--", file)
            .decode("utf8")
            .split("\0")
        )
        before = (
            git(root, "show", base + ":" + file).decode("utf8")
            if file in existed
            else ""
        )
        after = git(root, "show", head + ":" + file).decode("utf8")
        nodes = [
            n
            for n in ast.walk(ast.parse(after))
            if isinstance(n, ast.stmt)
            and not isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.lineno <= line <= n.end_lineno
        ]
        if not nodes:
            continue
        closest = min(nodes, key=lambda n: n.end_lineno - n.lineno)
        key = fingerprint(closest)
        if any(
            fingerprint(n) == key
            for n in ast.walk(ast.parse(before))
            if isinstance(n, ast.stmt)
        ):
            continue
        rule = {
            "id": "CAD-" + key[:12],
            "check": "rejected_statement",
            "files": [file],
            "digest": key,
            "rejected_commit": head,
            "reason": finding[:500],
        }
        folder = memory(root)
        folder.mkdir(exist_ok=True)
        (folder / (key + ".json")).write_text(
            json.dumps(rule, indent=2), encoding="utf8"
        )
        saved.append(rule)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    result = scan(args.root, args.staged)
    print("\n".join(result) if result else "Experience checklist passed.")
    sys.exit(bool(result))
