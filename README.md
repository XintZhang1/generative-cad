# Generative CAD

模型根据工单、符号关系和几何反馈决定建模序列。研究环境使用 DeepSeek V4.1 Flash。内网工程会话可以绑定站点的 Chat Completions 模型、本地 SGK 和按工位接口自检的 SGGCS 约束求解器。模型自行决定批次长度，设计师每次只看到下一条预测，改图会作废旧批次并重新编码反馈。GitHub 的 `main` 是日常开发主线。

通过 Python 或 MCP 接入设计应用，几何问题和失败回放由当前对话中的维护者审查。[内网接入与求解器注册](docs/intranet.md) · [真实钻模的三次长上下文实验及 STEP 实图](examples/rover-drill-fixture.md)

## 离线设计工作台

Forma CAD 提供本地三维视口、模型树及多方向预测侧栏。设计师可比较同一模型版本上的三个方向，调节半透明预览，再逐步采纳。Windows 私有离线包可直接双击启动。[工作台与内网模型接入](docs/workbench.md) · [界面实图与 STEP 验证记录](examples/workbench/README.md)

## 既有研究工单的本地入口

需要 Python 3.12 或 3.13。以下命令在仓库根目录的 PowerShell 中运行。设置环境变量 `DEEPSEEK_API_KEY` 或用 `DEEPSEEK_KEY_FILE` 指向本地密钥文件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe cad_next_step.py run --document examples/bicycle_pivot_sleeve.json
```

启动会立即开始预测。每行输入一个 JSON 对象，回车提交。`next` 只返回当前版本可采用的一步。未就绪时立即返回 `computing`，可再次查询。指定 `wait_s` 会让这条命令等待结果。

```jsonl
{"op":"next","wait_s":60}
{"op":"accept","ticket":"在此粘贴上条回复的 ticket"}
{"op":"next"}
{"op":"stop"}
```

| 操作 | 行为 |
| --- | --- |
| `observe` | 查看已确认的设计及环境 |
| `next` | 查看当前候选及原生检查结果。重复读取复用同一张票据 |
| `accept` | 采用已展示的一步，并开放下一步 |
| `reject` | 提交 `ticket` 和 `note`，反馈原因并作废整段候选 |
| `edit` | 提交 `changes` 和可选的 `note`，按新的边界条件重算 |
| `retry` | 在通信失败或本轮纠错耗尽后重新尝试 |
| `stop` | 停止会话，丢弃候选，将故障按组件整理给 Astra |

例如，交互中输入 `{"op":"edit","changes":{"bindings":{"height":0.014}},"note":"采用新版套筒长度"}` 可修改现有独立尺寸。尺寸按文档单位给定。模型端的操作继续引用 `$height`。

## 决策和环境

每个建模决策和每次反馈编码均使用 `thinking.type=disabled`。收到原生检查、失败诊断、检索结果或设计师修改后，程序先把这一批事实及前文送给 Flash。它在独立请求中自行发明、延续或修改编码，可返回任意非空 UTF-8 文本。程序逐字把返回值放入下一次决策的上下文。原始观测也保留在同一前缀中，以便核对。每条编码记录关联其原始反馈摘要、上一条编码和自己的内容哈希。候选分支拥有各自的记录。案例分别保存编码与决策的回执，可核对真实调用和缓存命中。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/) · [上下文缓存](https://api-docs.deepseek.com/guides/kv_cache/)

环境提供 CAD 操作注册表、引用与尺寸方程、设计师修改、工艺阶段、OCCT 拓扑和近切观测、求解器状态、装配约束及已配置的分析结果。模型可主动检查操作签名、特征、符号和分页拓扑，例如 `topology/blank/edges/0`。建模范围为每轴 ±500 m，几何精度为 1e-8 m，拓扑容差下限为 1e-5 m。CAE 当前支持基于实际受力面面积的名义法向载荷筛查。文档可用 `process_planning: "auto"` 请求模型提出可检查的阶段目标。

`--ahead 2` 是默认预计算深度，表示当前一步之后再预计算最多两步。后台在独立候选状态逐步编译、求解和测量。接受当前步骤后，已完成的后续候选可直接复用。设计师编辑或拒绝时，旧票据和在途回复一起失效。停止后立即停止接收新的建模操作。已经进入原生进程的最后一项检查会完成或到达其时限，再进行故障归档。已发往服务端的 HTTP 请求可能仍会结束，其返回值会被丢弃。模型也可以主动检查环境、查询工艺知识、向设计师提问或提出结束。

## 案例、工艺知识和故障

会话保存在本地 `.cad/design.sqlite3`。在设计师接受结束、存在已采用操作且有原生几何见证时，系统收录案例。案例包含输入文档或船体来源、版本、采用的操作与符号关系、设计师编辑、验证结果和提供方回执。基于该案例的工艺条目带有适用上下文、操作顺序、证明和案例 ID。每轮可主动调用 `{"kind":"search_knowledge","query":"..."}`，新会话也会按任务检索相关条目。工艺检索支持英文和中文双字词组。

原生执行使用独立进程。几何内核、约束引擎和 CAE 的异常、超时及数值不变量故障带版本、操作、原生阶段和复现记录入库。停止后可以查看 `awaiting_astra` 清单。程序会核对故障所依赖的前序操作是否真正被采用。仅在未采用分支上观测到的故障归入 `speculative_only`，保留复现信息。已确认路径上的历史故障按运行版本提供给模型。设计中超限的载荷、缺失引用、未满足的约束会反馈给当前决策轮。故障队列供 Astra 审查和修改。

```powershell
.\.venv\Scripts\python.exe cad_next_step.py cases
.\.venv\Scripts\python.exe cad_next_step.py search "through bore"
.\.venv\Scripts\python.exe cad_next_step.py triage
.\.venv\Scripts\python.exe cad_next_step.py verify
```

`cases` 导出 JSONL，`verify --cases PATH` 可在独立原生进程里重放导出的操作和设计师编辑，逐步核对环境及最终证明。这两个命令可在离线环境执行。通过顶层 `--store PATH` 指定案例库。

## 船体工单与验证

民船示例包括 KCS 前肩段的真实 IGES 船体截面，以及 NAPA OCX 中的横向甲板梁腹板。输入文件由发布者提供，下载时校验 SHA-256。工单由 DeepSeek 从现有船体和两个服务管路出发决定开孔对象、孔径关系及切割步骤。最终检查包括目标服务贯通、另一路保留材料，并分别改变两处管径和截面位置重放。

```powershell
.\.venv\Scripts\python.exe cad_next_step.py fetch-hull napa
.\.venv\Scripts\python.exe cad_next_step.py run --fixture napa --work-order window-1
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe quality_lint.py
```

目前发布 29 个可回放的 DeepSeek 建模案例。包括科考船 Gunnerus、Prusa 原厂 STEP、JPL 六轮教学车图纸和绘图机器人 openBrushograph 的原始 FreeCAD 特征树。工单可用 `python cad_next_step.py run --example brush_x_carriage` 直接进入交互。离线验证全库前分别运行 `fetch-hull napa`、`fetch-hull kcs` 和 `fetch-sources`。[工程实图、输入来源、验收方法与缓存实测](examples/engineering-cases.md) · [NAPA 模型来源](https://3docx.org/en/napa-designer) · [SIMMAN KCS](https://simman2020.kr/contents/KCS.php)
