"""Install the bundled operator skill and protect site credentials on Windows."""

import ctypes
import hashlib
import json
import os
import uuid
from pathlib import Path
from zipfile import ZipFile
from functools import lru_cache

SKILL_NAME = "forma-intranet-ops"
SKILL = Path(__file__).parent / "skills" / SKILL_NAME
SKILL_FILES = ("SKILL.md", "scripts/doctor.py")


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_bytes(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _manifest(bundle, mtime):
    return json.loads((bundle / "manifest.sha256.json").read_bytes())


def repair_runtime(bundle=None):
    bundle = Path(bundle or Path(__file__).resolve().parents[2])
    manifest = bundle / "manifest.sha256.json"
    if not manifest.is_file():
        return {"status": "source_checkout", "repaired": 0}
    files = _manifest(bundle, manifest.stat().st_mtime_ns)
    prefix = "runtime/python/Lib/site-packages/"
    installed = {
        k[len(prefix) :]: v
        for k, v in files.items()
        if k.startswith(prefix)
        and (
            ".dist-info/" not in k
            or k.endswith(("/METADATA", "/entry_points.txt", "/WHEEL"))
        )
    }
    site = bundle / prefix
    pending = {
        k
        for k, expected in installed.items()
        if not (site / k).is_file()
        or hashlib.sha256((site / k).read_bytes()).hexdigest() != expected
    }
    count = len(pending)
    if pending:
        for wheel in sorted((bundle / "wheels").glob("*.whl")):
            with ZipFile(wheel) as z:
                members = pending.intersection(z.namelist())
                if not members:
                    continue
                if hashlib.sha256(wheel.read_bytes()).hexdigest() != files.get(
                    wheel.relative_to(bundle).as_posix()
                ):
                    raise ValueError("离线 wheel 校验失败 " + wheel.name)
                for member in sorted(members):
                    data = z.read(member)
                    if hashlib.sha256(data).hexdigest() != installed[member]:
                        raise ValueError("依赖内容与离线清单不符 " + member)
                    atomic_bytes(site / member, data)
                    pending.remove(member)
            if not pending:
                break
        if pending:
            raise ValueError("请从原离线包恢复依赖 " + min(pending))
    return {"status": "checked", "checked": len(installed), "repaired": count}


def install(storage):
    runtime = repair_runtime()
    root = storage / "skills" / SKILL_NAME
    updated = []
    for rel in SKILL_FILES:
        dest, raw = root / rel, (SKILL / rel).read_bytes()
        if not dest.exists() or dest.read_bytes() != raw:
            atomic_bytes(dest, raw)
            updated.append(rel)
    return {
        "skill": SKILL_NAME,
        "installed": True,
        "updated": updated,
        "runtime": runtime,
    }


def credential_id(config):
    scope = [config.get(k) for k in ("mode", "base_url", "model")]
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


def _dpapi(data, decrypt):
    from ctypes import wintypes as w

    class Blob(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source, output = Blob(len(buf), buf), Blob()
    dll = ctypes.WinDLL("crypt32", use_last_error=True)
    func = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    func.argtypes = (
        ctypes.POINTER(Blob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        w.DWORD,
        ctypes.POINTER(Blob),
    )
    func.restype = w.BOOL
    if not func(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
        raise OSError("Windows 用户凭据保护不可用")
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes, free.restype = (ctypes.c_void_p,), ctypes.c_void_p
        free(output.data)


def read_credential(storage, config):
    path = storage / "credentials" / credential_id(config)
    if os.name == "nt" and path.is_file():
        return _dpapi(path.read_bytes(), True).decode()
    return None


def save_credential(storage, config, key, remember):
    path = storage / "credentials" / credential_id(config)
    if remember and key and os.name == "nt":
        atomic_bytes(path, _dpapi(key.encode(), False))
    else:
        path.unlink(missing_ok=True)
