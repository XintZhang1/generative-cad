"""Build a site-transfer bundle from the neutral runtime and privately supplied local adapter."""

import json
import zipfile
from hashlib import sha256
from pathlib import Path


def package(root, *, bridge_source, executable, wheelhouse, case_dir, destination):
    root, out = Path(root), Path(destination)
    case = json.loads((root/"examples/rover-drill-fixture.session.json").read_bytes())
    files = {p.relative_to(root).as_posix():p for p in (root/"intranet").glob("*.py")}
    for item in ("environment_codec.py","environment_trace.py","requirements-intranet.txt","quality/rover_fixture.py",
                 "docs/intranet.md","examples/rover-drill-fixture.md","examples/rover-drill-fixture.session.json",
                 "examples/renders/rover-drill-fixture.png"):
        files[item] = root/item
    for item in ("CMakeLists.txt","bridge.cpp"):
        files["native/sgk/"+item] = Path(bridge_source)/item
    files["bin/cad_sgk.exe"] = Path(executable)
    wheels = list(Path(wheelhouse).glob("*.whl"))
    if not wheels:
        raise ValueError("A resolved wheelhouse for the target platform is required")
    for p in wheels:
        files["wheels/"+p.name] = p
    for item in ("base.step","left_guide.step","right_guide.step","step-checks.json"):
        files["fixture/"+item] = Path(case_dir)/item
    order = json.loads(case["messages"][1]["content"])["document"]
    payloads = {"example-workorder.json": json.dumps(order,ensure_ascii=False,indent=2).encode(),
                "README.md": ("# 内网交付包\n\n适用于 Windows x64、CPython 3.13、SGK 1.4.10。"
                              "本包包含站点模型接口、MCP、可编译的自有适配层、已编译桥接程序和 Python 离线 wheels。"
                              "站点提供自有模型端点和已授权的 SGK 运行库，将授权文件放在 bin/cad_sgk.exe 旁。"
                              "完整接入示例和约束注册契约见 docs/intranet.md。"
                              "example-workorder.json 可直接作为 open_project 的 job。"
                              "对这张工单传入 verification=quality.rover_fixture.oracle 可启用原图验收。"
                              "fixture 中为独立回读验证过的三件 STEP。\n").encode()}
    out.parent.mkdir(parents=True,exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(files.items()):
            data=path.read_bytes()
            manifest[name]=sha256(data).hexdigest()
            archive.writestr(name,data)
        for name,data in payloads.items():
            manifest[name]=sha256(data).hexdigest()
            archive.writestr(name,data)
        archive.writestr("manifest.sha256.json",json.dumps(manifest,sort_keys=True,indent=2))
    return out
