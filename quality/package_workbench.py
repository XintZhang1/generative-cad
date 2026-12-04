"""Assemble the complete Windows x64 workbench for transfer to a disconnected site."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

EXCLUDED_BROWSER_FILES = {"interactive_ui_tests.exe", "setup.exe"}


def copy_tree(src, dst):
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def package(
    root,
    target,
    *,
    dependencies,
    crt,
    launcher,
    sgk_sdk,
    native,
    wheelhouse,
    solver_bridge=None,
):
    root, target = Path(root), Path(target)
    if target.exists():
        raise ValueError("Use an empty staging directory for each release")
    app = target / "app"
    runtime = target / "runtime"
    app.mkdir(parents=True)
    copy_tree(root / "workbench", app / "workbench")
    copy_tree(root / "intranet", app / "intranet")
    for name in ("deepseek_api.py", "environment_codec.py", "environment_trace.py"):
        shutil.copy2(root / name, app / name)
    for name in (
        "docs/intranet.md",
        "docs/workbench.md",
        "requirements-intranet.txt",
        "examples/workbench/flange-source.json",
    ):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, dest)
    for name in ("CMakeLists.txt", "bridge.cpp"):
        dest = target / "native/sgk" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "native/sgk" / name, dest)
    if solver_bridge is None:
        candidate = root / ".cad/sggcs-build/Release/cad_sggcs.exe"
        if candidate.is_file():
            solver_bridge = candidate
    if solver_bridge is not None:
        solver_dir = runtime / "sggcs"
        solver_dir.mkdir(parents=True)
        shutil.copy2(solver_bridge, solver_dir / "cad_sggcs.exe")
        for n in ("bridge.cpp", "CMakeLists.txt", "RapidJSON-LICENSE.txt"):
            dest = target / "native/sggcs" / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / "native/sggcs" / n, dest)
    copy_tree(dependencies / "python", runtime / "python")
    shutil.copytree(
        dependencies / "browser",
        runtime / "chromium",
        ignore=lambda path, names: [n for n in names if n in EXCLUDED_BROWSER_FILES],
    )
    lic = dependencies / "chromium-LICENSE.txt"
    shutil.copy2(lic, runtime / "chromium" / lic.name)
    libraries = runtime / "sgk"
    libraries.mkdir()
    for p in (sgk_sdk / "x64-win/bin").glob("*.dll"):
        shutil.copy2(p, libraries / p.name)
    if not (libraries / "SGGK_Topology.dll").is_file():
        raise ValueError("Missing SGK runtime")
    bridge = runtime / "bridge"
    bridge.mkdir()
    shutil.copy2(native, bridge / "cad_sgk.exe")
    shutil.copy2(sgk_sdk / "sggk.lic", bridge / "sggk.lic")
    for dll in crt.glob("*.dll"):
        shutil.copy2(dll, bridge / dll.name)
        if solver_bridge is not None:
            shutil.copy2(dll, solver_dir / dll.name)
    if not (bridge / "msvcp140.dll").is_file():
        raise ValueError("Missing application-local VC runtime")
    wheels = target / "wheels"
    wheels.mkdir()
    for whl in wheelhouse.glob("*.whl"):
        shutil.copy2(whl, wheels / whl.name)
    site = runtime / "python/Lib/site-packages"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--no-index",
            "--only-binary=:all:",
            "--no-compile",
            "--ignore-installed",
            "--find-links",
            str(wheels),
            "--target",
            str(site),
            "-r",
            str(target / "requirements-intranet.txt"),
        ],
        check=True,
    )
    # Wheel entry-point launchers embed the build machine's Python path. The desktop app uses Python APIs.
    if (site / "bin").is_dir():
        for exe in (site / "bin").iterdir():
            if exe.is_file():
                exe.unlink()
        if not any((site / "bin").iterdir()):
            (site / "bin").rmdir()
    (runtime / "python/python313._pth").write_text(
        "python313.zip\n.\nLib/site-packages\n../../app\nimport site\n",
        encoding="ascii",
    )
    shutil.copy2(launcher, target / "Forma CAD.exe")
    (target / "site.json").write_text(
        json.dumps(
            {
                "sgk_version": "1.4.10",
                "provider": {"mode": "replay"},
                "constraint_solver": {
                    "bridge": "runtime/sggcs/cad_sggcs.exe",
                    "runtime_dir": "runtime/sggcs",
                },
            },
            indent=2,
        ),
        encoding="utf8",
    )
    (target / "打开工作台.txt").write_text(
        "完整解压到本地目录，双击 Forma CAD.exe。\n首次启动即能离线预览和采纳随包案例。\n模型连接按钮可切换为内网 Chat Completions。设置保存在当前用户的 LocalAppData/‌FormaCAD/Workbench。\n详细操作和组件说明位于 docs/workbench.md。\n".replace(
            "‌", ""
        ),
        encoding="utf-8-sig",
    )
    shutil.copy2(dependencies / "components.json", target / "components.json")
    hashes = {}
    for path in sorted(target.rglob("*")):
        if path.is_file():
            with path.open("rb") as f:
                hashes[path.relative_to(target).as_posix()] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    (target / "manifest.sha256.json").write_text(
        json.dumps(hashes, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return hashes


def archive(directory, destination):
    # The original Chromium, font, wheel and embedded stdlib archives are already compressed.
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=4, allowZip64=True) as z:
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                z.write(p, "Forma CAD/" + p.relative_to(directory).as_posix())
