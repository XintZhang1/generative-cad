"""Isolated SGGCS worker and local, per-dimension capability negotiation."""

import hashlib
import json
import os
import re
import subprocess
from copy import deepcopy
from datetime import date
from pathlib import Path

from .compiler import GEOMETRY_M, Rejection
from .constraint_graph import FORMS, PointGraph, dimension


def license_status(path):
    try:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
    except FileNotFoundError:
        return {"code": "SOLVER_LICENSE_MISSING"}
    except OSError:
        return {"code": "SOLVER_LICENSE_UNREADABLE"}
    # A recognized expiry is sufficient to disable a dimension. The vendor runtime
    # alone decides whether any other format or otherwise current licence is valid.
    m = re.search(r"(?im)^\s*valid-to\s*=\s*(\d{4}-\d{2}-\d{2})\s*$", text)
    if m:
        try:
            end = date.fromisoformat(m[1])
        except ValueError:
            return {"code": "SOLVER_LICENSE_INVALID"}
        if end < date.today():
            return {"code": "SOLVER_LICENSE_EXPIRED", "valid_to": end.isoformat()}
    return {}


class SGGCSWorker:
    def __init__(self, directory, *, executable=None, timeout=20):
        self.directory = Path(directory).resolve()
        self.exe = (
            Path(executable).resolve()
            if executable is not None
            else self.directory / "cad_sggcs.exe"
        )
        self.timeout = timeout
        self._hashes = {}

    def runtime_id(self):
        # Keep changed binaries observable even when a supplier reuses a version label.
        aggregate = hashlib.sha256()
        for path in sorted(
            [self.exe, *self.directory.glob("*.dll")], key=lambda p: p.name.lower()
        ):
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if self._hashes.get(path, (None,))[0] != stamp:
                with path.open("rb") as f:
                    self._hashes[path] = (
                        stamp,
                        hashlib.file_digest(f, "sha256").digest(),
                    )
            aggregate.update(path.name.lower().encode() + b"\0" + self._hashes[path][1])
        return aggregate.hexdigest()

    def call(self, action, payload=None):
        try:
            if not self.exe.is_file():
                raise Rejection("SOLVER_BRIDGE_MISSING")
            if (
                action != "contract"
                and not (self.directory / "SGGCS_API.dll").is_file()
            ):
                raise Rejection("SOLVER_RUNTIME_MISSING")
            env = {
                **os.environ,
                "FORMA_SOLVER_API": str(self.directory / "SGGCS_API.dll"),
            }
            run = subprocess.run(
                [str(self.exe), action],
                cwd=self.exe.parent if action == "contract" else self.directory,
                env=env,
                input=json.dumps(payload, allow_nan=False).encode()
                if payload is not None
                else b"",
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise Rejection("SOLVER_NATIVE_TIMEOUT") from None
        except OSError as exc:
            raise Rejection("SOLVER_RUNTIME_LOAD", type(exc).__name__) from None
        if run.returncode:
            raise Rejection(
                "SOLVER_NATIVE_EXIT", f"0x{run.returncode & 0xFFFFFFFF:08X}"
            )
        lines = [
            line[9:]
            for line in run.stdout.splitlines()
            if line.startswith(b"CADSGGCS ")
        ]
        try:
            if len(lines) != 1:
                raise ValueError()
            result = json.loads(lines[0])
            if not isinstance(result, dict):
                raise ValueError()
            if result.get("code") in {
                "SOLVER_RUNTIME_MISSING",
                "SOLVER_RUNTIME_LOAD",
                "SOLVER_RUNTIME_PATH",
            }:
                raise Rejection(result["code"])
        except Rejection:
            raise
        except (ValueError, UnicodeError):
            raise Rejection("SOLVER_INTERFACE_MISMATCH") from None
        return result

    def license(self, d):
        return license_status(self.directory / f"sggcs_{d}d.lic")


def probe_graph(d, kind, reference=0.027):
    axes = "xyz"[:d]
    zeros = ["$origin"] * d
    if kind == "coincident":
        unknowns = list(axes)
        row = {"kind": kind, "a": ["$reference"] * d, "b": ["$" + a for a in axes]}
    elif kind == "equal_length":
        unknowns = ["coordinate"]
        row = {"kind": kind, "unknown": "coordinate", "known": "reference"}
    else:
        ax = axes.index(kind[-1]) if kind.startswith("offset_") else 0
        unknowns = ["coordinate"]
        point = zeros.copy()
        point[ax] = "$coordinate"
        row = {"kind": kind, "a": zeros, "b": point, "value": "$reference"}
    return PointGraph(
        {
            "known_m": {"origin": 0.0, "reference": reference},
            "unknowns": unknowns,
            "constraints": [row],
            "tolerance_m": GEOMETRY_M,
        },
        default_dimension=d,
    )


class SGGCS:
    def __init__(self, directory, *, executable=None, worker=None):
        self.worker = (
            SGGCSWorker(directory, executable=executable) if worker is None else worker
        )
        self._info = {}
        self.signs = {}

    def _check_dimension(self, d, available):
        denied = self.worker.license(d)
        if denied:
            return {"status": "unavailable", **denied, "constraints": []}
        passed = []
        failures = {}
        for kind in FORMS:
            if kind == "offset_z" and d == 2:
                continue
            required = {"projection"}
            if kind in ("coincident", "distance"):
                required.add(kind)
            if not required.issubset(available):
                failures[kind] = "SOLVER_EQUATION_UNAVAILABLE"
                continue
            candidates = (self.signs.get(d, 1),)
            if kind == "offset_x":
                candidates = (1, -1)
            for sign in candidates:
                try:
                    for reference in (
                        (0.027, -0.013) if kind.startswith("offset_") else (0.027,)
                    ):
                        graph = probe_graph(d, kind, reference)
                        values = graph.certify(
                            self.worker.call("solve", graph.packet(sign))
                        )["values_m"]
                        if any(
                            abs((abs(v) if kind == "distance" else v) - reference)
                            > graph.tol
                            for v in values.values()
                        ):
                            raise Rejection("SOLVER_PROBE_READBACK")
                    if kind == "offset_x":
                        self.signs[d] = sign
                    passed.append(kind)
                    break
                except Rejection as exc:
                    failures[kind] = exc.code
                    if exc.code in {
                        "SOLVER_NATIVE_EXIT",
                        "SOLVER_NATIVE_TIMEOUT",
                        "SOLVER_RUNTIME_LOAD",
                    }:
                        return {
                            "status": "unavailable",
                            "code": exc.code,
                            "constraints": [],
                        }
            if kind in passed:
                failures.pop(kind, None)
        return {
            "status": "ready" if passed else "unavailable",
            "constraints": sorted(passed),
            **({"failed_probes": failures} if failures else {}),
            **({} if passed else {"code": "SOLVER_PROBE_FAILED"}),
        }

    def refresh(self):
        info = {
            "protocol": "cad-constraints/1",
            "id": "SGGCS",
            "units": "m",
            "constraints": [],
        }
        self.signs = {}
        try:
            contract = self.worker.call("contract")
            header = contract.get("headers_sha256")
            if (
                contract.get("protocol") != 1
                or not isinstance(header, str)
                or not re.fullmatch(r"[0-9a-f]{64}", header)
            ):
                raise Rejection("SOLVER_INTERFACE_MISMATCH")
            info.update(bridge_protocol=1, headers_sha256=header)
            desc = self.worker.call("describe")
            if any(
                desc.get(k) != contract.get(k)
                for k in ("protocol", "headers_sha256", "dimensions", "equations")
            ):
                raise Rejection("SOLVER_INTERFACE_MISMATCH")
            if (
                desc.get("protocol") != 1
                or not isinstance(desc.get("sdk_version"), str)
                or not desc["sdk_version"]
                or not isinstance(desc.get("dimensions"), list)
                or not all(type(d) is int for d in desc["dimensions"])
                or not isinstance(desc.get("equations"), list)
                or not all(isinstance(k, str) for k in desc["equations"])
            ):
                raise Rejection("SOLVER_INTERFACE_MISMATCH")
            info.update(
                version=desc["sdk_version"],
                bridge_protocol=1,
                runtime_sha256=self.worker.runtime_id(),
            )
            dims = {
                str(d): self._check_dimension(d, set(desc["equations"]))
                if d in desc["dimensions"]
                else {
                    "status": "unavailable",
                    "code": "SOLVER_DIMENSION_UNAVAILABLE",
                    "constraints": [],
                }
                for d in (2, 3)
            }
            kinds = sorted({k for v in dims.values() for k in v["constraints"]})
            info.update(dimensions=dims, constraints=kinds)
            if kinds:
                info.update(
                    status="registered",
                    forms={k: FORMS[k] for k in kinds},
                    point_format="Each point is a 2- or 3-element list of $symbol coordinates in metres. offset axes measure b minus a. Use the constraints listed for that dimension.",
                )
            else:
                codes = {v["code"] for v in dims.values()}
                info.update(
                    status="unavailable",
                    code=codes.pop()
                    if len(codes) == 1
                    else "SOLVER_DIMENSIONS_UNAVAILABLE",
                )
        except (Rejection, OSError, ValueError, TypeError) as exc:
            info.update(
                status="unavailable",
                code=exc.code
                if isinstance(exc, Rejection)
                else "SOLVER_INTERFACE_MISMATCH",
            )
        self._info = info
        return deepcopy(info)

    def describe(self):
        return deepcopy(self._info) if self._info else self.refresh()

    def solve(self, request):
        dims = self.describe().get("dimensions", {})
        kinds = {r["kind"] for r in request["constraints"]}
        default = next(
            (
                d
                for d in (2, 3)
                if kinds.issubset(dims.get(str(d), {}).get("constraints", []))
            ),
            2,
        )
        d = dimension(request["constraints"], default)
        entry = dims.get(str(d), {})
        if entry.get("status") != "ready":
            raise Rejection(
                entry.get(
                    "code", self._info.get("code", "SOLVER_DIMENSION_UNAVAILABLE")
                )
            )
        if any(r["kind"] not in entry["constraints"] for r in request["constraints"]):
            raise Rejection("UNSUPPORTED_CONSTRAINT", f"{d}D")
        if deny := self.worker.license(d):
            raise Rejection(deny["code"])
        graph = PointGraph(request, default_dimension=d)
        return graph.certify(
            self.worker.call("solve", graph.packet(self.signs.get(d, 1)))
        )
