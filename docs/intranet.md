# 内网模型与 SGK 工程会话

设计应用把工单、已有符号和约束交给一个工程会话。模型一次提出任意长度的操作批，设计师每次看到一条待采用的操作。应用在采纳时编译并调用几何内核。一次模型决策可以同时提交末尾的完工请求。会话在批次耗尽、编译失败或设计师改图后，把本轮原始事实交给模型编码。下一次决策能读到原始观测、模型自己写的编码、已占用的符号名和最终交付件名。

## 从设计应用接入

`intranet.site.open_project` 接受指定的 Chat Completions 地址、模型名、几何适配器和可选约束适配器。MCP 是可选的 Streamable HTTP 接口。设计应用也可直接调用同一会话。下面的 `site_config` 由部署方提供，`job` 是应用从工单加载的字典。

```python
from intranet.sgk import SGK
from intranet.site import open_project
from intranet.server import create_app

geometry = SGK(site_config.bridge_executable, site_config.sgk_runtime_dir,
               sdk_version=site_config.sdk_version)
session = open_project(job, geometry=geometry,
                       model_url=site_config.model_base_url,
                       model_id=site_config.model_name,
                       api_key=site_config.model_key,
                       audit_path=site_config.private_trace_path)
app = create_app(session, allowed_hosts=site_config.mcp_hosts,
                 allowed_origins=site_config.designer_origins)
```

把 `app` 交给站点已有的 ASGI 宿主。标准 MCP 客户端在 `/mcp` 初始化，使用 `tools/list` 查看操作。`cad_next` 返回一张对应当前版本的单步票据，`cad_accept` 采纳它。`cad_preview` 在指定版本上预演一批动作并返回有效前缀和首次错误。`cad_observe`、`cad_probe`、`cad_edge_tolerances` 可查询实体度量、点体关系和局部边容差。部署方把每个会话绑定到相应项目的已认证设计界面。暴露给内网时按访问地址配置允许的 Host 和 Origin。

`model_url` 应是含实际 API 前缀的基址，例如 `http://model.internal:8000/v1`，客户端在其后追加 `/chat/completions`。请求只含模型名、messages 和输出预算。支持 JSON 模式的服务可设置 `json_mode=True`。无密钥的本地服务可省略 `api_key`。服务返回的模型名和可用的 token 计量进入回执。只配置这个端点就能运行，模型调用使用直连网络，不读取公网 API 或环境代理配置。

改图由宿主提交。以当前票据的版本号作为 `expected_revision`，可避免覆盖另一位设计者刚刚采纳的操作。

```python
offer = session.next()
session.edit("右导套改成无凸缘齐平，板材使用 10 mm 厚料。",
             bindings={"stock_h": 0.010}, expected_revision=offer["revision"])
updated_offer = session.next()
session.accept(updated_offer["ticket"])
```

改图会重新计算已提交的符号依赖和实体、作废旧票据与未采用的候选。网络请求可以与改图并发。过期回复无法推进新版本。内核进程仅延长已验证的指令前缀，分支发生分歧时重新构建。布尔运算使用独立的操作数副本。关闭会话调用 `session.close()`，配置了 `audit_path` 时会原子写入原始反馈、编码、模型用量、已采用指令和失败记录，供对话中的维护者复查。导出通过 `session.export(folder)`。

## 几何适配边界

本地离线包的 `native/sgk/bridge.cpp` 和 `CMakeLists.txt` 封装了 1.4.10 的 SDK 调用。包内 `bin/cad_sgk.exe` 是 Windows x64 Release 构建。在目标机提供同版本运行库目录，按照授权将 `sggk.lic` 放在适配器可执行文件旁。此布局已用独立目录验证布尔运算。公共仓库提供中立的 Python 客户端，厂商头文件、二进制 SDK 和授权文件由内网侧提供。

SDK 签名变化时可在这个小桥接层重编，Python 侧仍按同一协议访问。也可以将站点适配器直接作为 `geometry=` 传入。所需方法是 `describe()`、`inspect(commands, *, probes=(), exports=())` 和 `close()`。`inspect` 返回按指令排序的实体度量和按请求排序的点体分类。适配器必须验证每条新建实体指令。返回的量使用 m、m²、m³。

当前 SGK 桥接支持长方体、圆柱、圆锥、并、交、差、拓扑校验、逐边容差读取、点体分类和 STEP 导出。布尔指令返回单个连通实体，多体结果会产生编译反馈。站点可以在 `geometry.operations` 中注册 `NativeOperation(parameters, lower)` 扩展指令。以 `$` 开头的形参引用长度符号，以 `@` 开头的参数引用已提交实体，`lower` 负责新操作的几何约束、坐标界限和原生调用构造。新操作签名会自动进入模型上下文。曲面放样、扫掠等需要由相应适配器实现。

几何精度为 1e-8 m，基础实体在三轴上的完整包围范围限定于 −500 至 +500 m。边容差查询同时返回内核原值和应用侧按 1e-5 m 下限计算的局部容差。该下限属于本应用的工作策略，SDK 内部拓扑和容差存储仍取决于厂商实现。边序号属于指定实体和版本。

## SGGCS 内网接口

Windows x64 工作台随包提供自研的 `runtime/sggcs/cad_sggcs.exe`。站点将匹配的 SGGCS x64 Release DLL、所需依赖及有效的二维和三维授权放在该目录。要复用现有站点安装，修改包根目录 `site.json` 中的 `constraint_solver.runtime_dir`。如果站点版本要求授权与可执行文件同目录，可将桥接程序放入站点运行目录，并同时调整 `bridge`。相对路径从离线包根目录解析，绝对路径直接使用。

```json
{
  "constraint_solver": {
    "bridge": "runtime/sggcs/cad_sggcs.exe",
    "runtime_dir": "runtime/sggcs"
  }
}
```

工作台启动、重开本地模型工程以及在“模型连接”保存内网配置时，宿主检查本机接口。几何桥接返回自身编译接口的版本与指令。SGGCS 桥接可以在纯净环境报告协议版本和所用头文件的 SHA-256 指纹，接入厂商运行库后再读取实际 DLL 版本并检查运行库指纹。各维度的许可与能力单独检查，只有成功求解校准图并通过独立坐标校验的约束，才会进入该维度的模型上下文。运行库缺失时，工作台仍可处理几何工单。重新安装或更换 SDK 后，重新保存模型连接即可重检。与已保存工况有差异时，宿主追加 `interfaces_updated`，失效的预计算会被丢弃。已提交的符号序列会用新接口重新验证，验证失败时暂停预测和 STEP 导出。之前的消息和请求摘要可以继续审计。重新打开使用了缺失求解器的工程时，工作台会保留可恢复的工程文件。

模型通过 `solve` 引用符号。点的各轴坐标均为 `$符号`，数组长度区分二维与三维，驱动尺寸来自工单。桥接覆盖点重合 `coincident`、点距 `distance`、有向轴偏移 `offset_x/y/z` 和标量等长 `equal_length`。具体工位可用的子集以 `cad_capabilities` 的 `constraints.dimensions` 和 `forms` 为准。以下二维图表示孔中心相对于基准原点的两个有向偏移。

```json
{
  "op": "solve",
  "unknowns": ["hole_x", "hole_y"],
  "constraints": [
    {"kind":"offset_x","a":["$zero","$zero"],"b":["$hole_x","$hole_y"],"value":"$pitch_x"},
    {"kind":"offset_y","a":["$zero","$zero"],"b":["$hole_x","$hole_y"],"value":"$pitch_y"}
  ]
}
```

每次求解从厂商 API 回读坐标，检查锚点、共享符号、米制残差和解处的雅可比秩，局部欠约束会产生反馈。几何上存在离散多解时，局部自由度可以为零。使用方向或额外约束表达工单要求的解支。

Python 宿主可传 `open_project(..., sggcs_runtime=目录, sggcs_bridge=可执行文件)`。私有包内的 `native/sggcs` 含自研桥接源码。供应商 C++ ABI 变更后，用站点 SDK 的 `include` 和 `x64-win/lib/Release/SGGCS_API.lib` 重新编译该目录的 CMake 工程，配置 `SGGCS_ROOT` 为站点 SDK 根目录。公共仓库只维护模型协议、符号编译和集成代码。

## 注册其他约束求解器

在宿主启动时执行 `SolverRegistry.register(adapter)`，或将同一对象作为 `solver_adapter=` 传给 `open_project`。对象需要提供以下两种方法。

| 方法 | 输入或返回 |
| --- | --- |
| `describe()` | 返回 `{"protocol":"cad-constraints/1","id":"site-solver","version":"站点版本","units":"m","constraints":["equal_length"]}`。枚举真实支持的约束。 |
| `solve(request)` | 请求包含 `unknowns`、`constraints`、`known_m`、`tolerance_m`。返回状态、与请求一一对应的 `values_m`、`degrees_of_freedom` 和 `max_residual_m`。 |

注册和服务地址由宿主控制。运行时只接受有限数值、未定自由度为零且最大残差不超过几何精度的求解结果。适配器负责将其约束族的残差规范化到米。欠约束、过约束、缺后端和超差进入下一轮反馈。改动已知尺寸时，已提交的约束图会重新求解。工单可用 `required_constraint_solves` 声明必须完成的图，每项含 `unknowns` 和 `constraints`。必需图未解时无法完工。纯几何工单可以在 `not_registered` 状态下完成。

## 回放与验收

`intranet.replay.audit(trace)` 使用原始观测、模型输出和请求摘要复核编码链。`replay(trace, geometry, verify)` 可离线按当时的顺序重放模型批次和设计师变更。工单验收通过宿主提供的 `verification(geometry, program, indexes, job)` 完成，可按原图检查几何量、材料和装配关系。仅提供几何通用检查时，完工回执中的工单专属 `checks` 为空。内网运行依赖列在 `requirements-intranet.txt`。公开图纸读取和独立 STEP 复核属于实验工具，内网运行时按已给定的工单数据工作。

[钻模试验记录](../examples/rover-drill-fixture.md) · [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) · [Chat Completions 接口](https://platform.openai.com/docs/api-reference/chat/create)

## 既有几何回归

OCCT 交换比较现用同一张非破坏式相交分割计算多料和缺料，并检查两个定向差的形体有效性。解析回归件的多料为 300 mm³、缺料为 500 mm³，两输入 B-rep 的序列化内容在检查前后相同。对 Prusa 挤出机本体和 Y 电机座各测三次，本机比较中位时长分别由 1.99 s 降至 1.16 s、由 1.07 s 降至 0.95 s。两件旧 STEP 的定向差仍生成无效拓扑，回执保留 `INCONCLUSIVE_BOOLEAN` 及失败方向。它们的原生 BREP 与本次钻模的 STEP 各有独立验收记录。
