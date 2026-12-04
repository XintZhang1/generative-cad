"""Local transport to the site's SGK adapter. One immutable native prefix per worker."""

import json
import os
import queue
import subprocess
import threading
from pathlib import Path

from .compiler import GEOMETRY_M, TOPOLOGY_M, SIGNATURES, Rejection


class SGK:
    def __init__(self, executable, runtime_dir, *, sdk_version, timeout=30):
        self.executable = Path(executable).resolve(strict=True)
        self.runtime_dir = Path(runtime_dir).resolve(strict=True)
        self.version = sdk_version
        self.timeout = timeout
        self._lock = threading.Lock()
        self._process = None
        self._prefix = []
        self._stats = []

    def describe(self):
        return {"id": "sgk", "version": self.version, "bridge_protocol": 1,
                "operations": [k for k in SIGNATURES if k != "derive"],
                "checks": ["body_topology", "area_m2", "volume_m3", "counts", "classify_point",
                           "edge_tolerances", "step_export"]}

    def check_interface(self):
        """Read the loaded bridge's version and dispatch table without changing its native prefix."""
        with self._lock:
            try:
                if self._process is None:
                    self._start()
                reply = self._send("interface")
                if not reply.startswith("INTERFACE "):
                    raise ValueError("invalid handshake")
                r = json.loads(reply[10:])
                if (r.get("protocol") != 1 or not isinstance(r.get("version"), str) or not r["version"]
                    or any(not isinstance(r.get(k), list) or not all(isinstance(x,str) for x in r[k])
                           for k in ("operations","checks"))):
                    raise ValueError("unsupported geometry interface")
                return {"id":"sgk","version":r["version"],"bridge_protocol":1,
                        "operations":sorted(set(r["operations"]) & (SIGNATURES.keys()-{"derive"})),
                        "checks":sorted(set(r["checks"]))}
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self._stop()
                raise Rejection("GEOMETRY_INTERFACE_MISMATCH") from exc

    def _start(self):
        env = os.environ.copy()
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join((str(self.runtime_dir), env.get(key, "")))
        self._process = subprocess.Popen(
            [str(self.executable)], cwd=self.executable.parent, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._replies = queue.Queue()
        def read_frames(pipe, replies):
            try:
                for raw in pipe:
                    if raw.startswith(b"CAD1 "):
                        replies.put(raw[5:].decode("utf8", errors="replace").strip())
            finally:
                replies.put(None)
        self._reader = threading.Thread(target=read_frames, args=(self._process.stdout, self._replies), daemon=True)
        self._reader.start()
        if self._receive() != "READY":
            raise Rejection("BRIDGE_PROTOCOL")

    def _receive(self):
        try:
            answer = self._replies.get(timeout=self.timeout)
        except queue.Empty:
            raise Rejection("KERNEL_TIMEOUT") from None
        if answer is None:
            raise Rejection("KERNEL_EXIT")
        if answer.startswith("ERROR "):
            raise Rejection("KERNEL_REJECTED", answer[6:][:240])
        return answer

    def _send(self, line):
        self._process.stdin.write((line + "\n").encode("utf8"))
        self._process.stdin.flush()
        return self._receive()

    def _stop(self):
        proc = self._process
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self._reader.join(timeout=1)
            proc.stdout.close()
        self._process, self._prefix, self._stats = None, [], []

    def close(self):
        with self._lock:
            self._stop()

    def _align(self, commands):
        shared = min(len(self._prefix), len(commands))
        if self._prefix[:shared] != commands[:shared]:
            self._stop()
        if self._process is None:
            self._start()
        for cmd in commands[len(self._prefix):]:
            row = self._send(" ".join(map(str, cmd))).split()
            if len(row) != 6 or row[0] != "SOLID":
                raise Rejection("BRIDGE_PROTOCOL")
            self._stats.append(dict(zip(("volume_m3", "area_m2", "faces", "edges", "vertices"),
                                        [float(row[1]), float(row[2]), *map(int, row[3:])])))
            self._prefix.append(cmd)

    def inspect(self, commands, *, probes=(), exports=()):
        with self._lock:
            try:
                self._align(commands)
                positions = []
                for index, xyz in probes:
                    row = self._send(" ".join(map(str, ("probe", index, *xyz, GEOMETRY_M)))).split()
                    if len(row) != 2 or row[0] != "POINT":
                        raise Rejection("BRIDGE_PROTOCOL")
                    positions.append({"0": "unknown", "1": "boundary", "2": "boundary", "3": "boundary",
                                      "4": "inside", "5": "outside"}[row[1]])
                for index, dest in exports:
                    path = Path(dest).resolve()
                    if any(c in str(path) for c in "\r\n") or self._send(f"export {index} {path}") != "EXPORTED":
                        raise Rejection("STEP_EXPORT_FAILED")
                return [row.copy() for row in self._stats[:len(commands)]], positions
            except (OSError, KeyError, ValueError) as exc:
                self._stop()
                if isinstance(exc, Rejection):
                    raise
                raise Rejection("KERNEL_TRANSPORT", type(exc).__name__) from None

    def edge_tolerances(self, commands, index):
        with self._lock:
            try:
                self._align(commands)
                row = self._send(f"edges {index}").split()
                if row[0] != "EDGES" or len(row)-1 != self._stats[index]["edges"]:
                    raise Rejection("BRIDGE_PROTOCOL")
                native = list(map(float, row[1:]))
                return {"native_m": native, "effective_m": [max(v, TOPOLOGY_M) for v in native],
                        "policy_floor_m": TOPOLOGY_M}
            except (OSError, ValueError, IndexError) as exc:
                self._stop()
                if isinstance(exc, Rejection):
                    raise
                raise Rejection("KERNEL_TRANSPORT", type(exc).__name__) from None

    def mesh(self, commands, index):
        """Tessellate the requested native body without altering the committed document."""
        with self._lock:
            try:
                self._align(commands)
                response = self._send(f"mesh {index}")
                if not response.startswith("MESH "):
                    raise Rejection("BRIDGE_PROTOCOL")
                return json.loads(response[5:])
            except (OSError, ValueError) as exc:
                self._stop()
                if isinstance(exc, Rejection):
                    raise
                raise Rejection("KERNEL_TRANSPORT", type(exc).__name__) from None
