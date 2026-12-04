"""Launch a loopback workspace with the browser shipped in the transfer directory."""

import ctypes
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn
from intranet.sgk import SGK
from intranet.sggcs import SGGCS
from intranet.providers import SolverRegistry
from .desktop_state import Workbench
from .http_app import create_ui_app


def launch(bundle, *, browser_options=()):
    bundle = Path(bundle).resolve()
    data = (
        Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "FormaCAD" / "Workbench"
    )
    data.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=data / "workbench.log", level=logging.INFO)
    native = bundle / "runtime/bridge/cad_sgk.exe"
    libs = bundle / "runtime/sgk"
    browser = bundle / "runtime/chromium/chrome.exe"
    for path in (native, browser):
        if not path.is_file():
            raise FileNotFoundError(path)
    config = json.loads((bundle / "site.json").read_bytes())

    def geometry():
        return SGK(native, libs, sdk_version=config["sgk_version"])

    binding = config.get("constraint_solver", {})
    solver = SolverRegistry()
    solver.register(
        SGGCS(
            bundle / binding.get("runtime_dir", "runtime/sggcs"),
            executable=bundle / binding.get("bridge", "runtime/sggcs/cad_sggcs.exe"),
        )
    )
    app = Workbench(
        geometry, data, solver=solver, default_config=config.get("provider")
    )
    token = secrets.token_urlsafe(32)
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(
                    create_ui_app(app, token), log_config=None, access_log=False
                )
            )
            thread = threading.Thread(
                target=server.run, kwargs={"sockets": [sock]}, daemon=True
            )
            thread.start()
            until = time.monotonic() + 15
            while not server.started and thread.is_alive() and time.monotonic() < until:
                time.sleep(0.05)
            if not server.started:
                raise RuntimeError("本地工作台服务未启动")
            url = f"http://127.0.0.1:{port}/#{token}"
            args = [
                str(browser),
                "--app=" + url,
                "--user-data-dir=" + str(data / "browser"),
                "--window-size=1470,900",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-sync",
                "--disable-default-apps",
                "--disable-extensions",
                "--disable-background-mode",
                "--disable-breakpad",
                "--disable-domain-reliability",
                "--no-proxy-server",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
            ]
            proc = subprocess.Popen(
                [*args, *browser_options],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            proc.wait()
            server.should_exit = True
            thread.join(timeout=10)
    finally:
        app.close()


def main():
    handle = None
    if sys.platform == "win32":
        from ctypes import wintypes

        native = ctypes.WinDLL("kernel32", use_last_error=True)
        native.CreateMutexW.argtypes = (
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        )
        native.CreateMutexW.restype = wintypes.HANDLE
        native.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = native.CreateMutexW(None, False, "Local\\FormaCAD.Workbench")
        if handle and ctypes.get_last_error() == 183:
            native.CloseHandle(handle)
            ctypes.windll.user32.MessageBoxW(
                0, "工作台已打开，请切换到现有窗口。", "Forma CAD", 64
            )
            return
    try:
        launch(Path(__file__).resolve().parents[2])
    except Exception as exc:
        logging.exception("Workbench startup")
        if sys.platform == "win32":
            ctypes.windll.user32.MessageBoxW(0, str(exc), "Forma CAD", 16)
        raise
    finally:
        if handle:
            native.CloseHandle(handle)
