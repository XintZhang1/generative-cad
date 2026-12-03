# DeepSeek 与 CAD 环境的交互

主任务是补全设计师正在编辑的建模序列。每轮由 DeepSeek V4.1 Flash 选择一个符号操作、查询、修改提议、提问或结束。当前在线调用统一关闭思考。服务端模型映射、响应型号、结束标记及 JSON 均在本机检查。产品模式 `assist`、`teacher` 与后台 `maintenance` 共享这个设置。设为 `local` 时可重放、检查已有设计。

## 一轮中谁做什么

| 环节 | 交给模型的事实 | 决定或验证 |
| --- | --- | --- |
| 设计任务 | 工单、阶段目标、允许的工序、已采用的动作、设计师拒绝或修改的原因 | 模型选择施工对象、下一步、何时提问或结束。阶段有退出条件时，本机复核。 |
| 符号 | 稳定特征 ID、量纲、已有关系、独立量是否绑定、可追踪的尺寸来源、真实通孔或盲孔证据 | 模型提出等式和引用。编译器检查引用顺序、类型、循环依赖，再用本地绑定求值。 |
| 几何和约束 | 有效实体、面型、布尔追踪、接触和近切观测、草图约束和求解状态 | OCCT 重放，草图求解器报告实测状态。双销装配由 SolveSpace 求解位姿及自由度，并用 OCCT 检查销孔通行、接触和行程。 |
| CAE 与尺寸验收 | 载荷面、支承面、局部面积、名义面力是否越界、所需孔径与实际圆柱壁的关系 | 已声明的名义面力筛查和通孔约束会在尺寸变化后重算，未满足的必需条件会拒绝结束。 |
| 采用 | 所属修订、试执行结果、冲突证据 | 设计师可采用、拒绝或修改。批量推演单独记录为模拟采用；交互采用与模拟采用可分别统计。 |

通用文档使用仓库登记的 CadQuery 指令目录，包含曲线、曲面、草图、布尔、放样、扫掠和局部容差。船体试验另有一个可实测的管穿构件指令子集。两者通过同一个决策循环工作。米制工程使用现有的几何精度、拓扑精度与坐标域策略，分别为 `1e-8 m`、`1e-5 m` 和每轴 `[-500, 500] m`。[通用环境](cad_environment.py) · [船体环境](passage_environment.py) · [工程单位与局部容差](local_topology.py)

## 环境反馈与缓存

会话从稳定的指令目录和首次实测快照开始。后续请求原样保留此前的消息，追加模型给出的动作和环境生成的事件。一次错误的孔径引用可以产生如下记录。

```json
{"schema":"cad-environment/1","event":"check_failed","revision":2,"attempted":{"operation":"hole","receiver":"plane","feature":"bored"},"check":{"source":"symbolic_solver","code":"needs_binding","symbols":["bore"]},"committed":false,"repair_scope":"current decision","rewind":null}
```

下一轮可以提出 `bore = half(outside)`、查询符号来源或让设计师绑定。已采用的修订会追加状态差量，包含更新、追加和消失的字段。模型可提出 `revise` 来重放本轮生成的某个先前动作及其下游。尝试不成功时，原提交历史可继续编辑。超出上下文保留预算时，以当前实测快照和最近一条诊断开始新的缓存前缀。[事件编码](environment_trace.py) · [决策循环](cad_decision_loop.py)

日志保存模型的动作、工具诊断及 API 收据。按记录顺序，将前一次请求的前 `request_delta.keep` 条消息与本次 `request_delta.append` 拼接，即可逐字还原模型输入。首次请求和新快照将 `keep` 置零。历史格式的 `request` 字段已经包含该轮完整输入。缓存比例按服务端回传的命中和未命中输入 token 加权计算。模型试执行失败会反馈给下一轮，在线重放设计师提交的文档或修改时发生的原生失败才进入维护队列。离线复核旧版实验时，逐次核对原始请求、收据校验和与当时的模型设置。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/) · [DeepSeek 上下文缓存](https://api-docs.deepseek.com/guides/kv_cache/)

## 本地 MCP

决策调用返回截断或无效 JSON 时，日志保留该次请求、耗时和可取得的服务端计数，再追加下一轮诊断。API 统计分别列出发出的补全请求数、总尝试数和缺少收据的次数。批量模式的步数上限只计已采用的编辑。达到上限仍可请求结束、查询或询问设计师。若模型继续提出编辑，环境在试执行前停止。

```powershell
.\.venv\Scripts\python.exe cad_next_step.py --mcp --document examples/bicycle_pivot_sleeve.json --rollout 8
.\.venv\Scripts\python.exe cad_next_step.py --mcp --fixture napa --work-order window-2 --journal out/shift-session.jsonl
```

第二条命令从标准输入接收逐行 JSON。发送 `{"op":"suggest"}` 取得已检查的提案和票据，发送 `{"op":"accept","ticket":"返回的票据"}` 采用它。发送 `{"op":"edit","changes":{"context":"下一班先冲洗生活水管线"},"note":"更改交付顺序"}` 后，之前的票据失效。`--rollout` 设置保护上限，模型可以提前停止。

其他 MCP 客户端可直接以仓库虚拟环境的 Python 启动 `cad_mcp.py --document <文件>`。服务通过 stdio 提供 `cad_observe`、`cad_inspect`、`cad_trial`、`cad_finish`、`cad_adopt`、`cad_edit`。首次状态句柄为 `root`。宿主把模型的结构化动作转成工具调用，再把工具结果编入下一轮。通用界面和独立 MCP 进程共享相同的符号和原生检查。服务内的采用仅作用于当前私有工作区。[MCP 实现](cad_mcp.py) · [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

## 继承的研究与边界

- 建模序列简化保留最初输入、设计师编辑及符号依赖。旧版板件导入会把简化后的结果与原始 OCCT 材料体比较。
- 确定性引用错误归入编译诊断。两个几何上都能建设的选择，其工艺优先级用独立工单评分。真实建模失败仍可进入按版本追踪的维护流程。
- 相同几何配相反工单、改变被选或未选管径、移动构件、设计师拒绝和修订，均可用来测量模型是否真正读取环境。实测聚焦任务完成、符号约束、几何、修复轮数、时延和缓存。
- 已有 CPU 解码器、RL 对比、公开数据及实验日志保留为历史对照。用户反馈可以用于改进工具、提示与回归集；本次训练的本地替代决策器见 [显卡解码器对照](LOCAL_TRACE_DECODER.md)。扩散预览使用已验证几何；尺寸与材料验收读取原生实体。
- 目前 CAE 实现覆盖单实体上一对相向平面的名义法向面力。全场有限元、通用装配求解、跨版本完整拓扑命名仍是研究项。新增尺寸要求目前由设计输入以符号契约声明，文本目标的正确性还需要独立验收。

## 复现实验

旧版推荐器仍可用于历史对照。已有的第三方适配器如果通过 `.service` 原样转发参数，且内部实现必须接收 `record_failures`，调用归档版 `predict` 或 `checked_rollout` 时可传 `evidence_target=adapter.service`，无需修改适配器源码。公开 `__wrapped__` 的透明适配器会自动沿用内层签名。自行决定是否记录的适配器保留对该参数的控制。

```powershell
.\.venv\Scripts\python.exe environment_study.py --out out/mcp-study-new
Copy-Item out/mcp-study-new/report.json out/mcp-study-new-live-manifest.json
.\.venv\Scripts\python.exe environment_study.py --replay --out out/mcp-study-new --manifest out/mcp-study-new-live-manifest.json
.\.venv\Scripts\python.exe -m unittest test_deepseek_environment test_cad_environment_protocol
```

在线试验使用 KCS、NAPA 两个船舶几何各配两份优先级相反的民用工单，另有自行车轴套的符号通孔和面力验收。回放模式读取本地收据、独立重建实体，统计工单和几何成功数。相同的五个任务在改进指令签名前完成 3 个，修正后经 MCP 实测完成 5 个。27 次无思考调用累计命中 37,632 个输入 token，未命中 11,563 个，按 token 加权为 76.5%。五个任务用于查错和复现，泛化结论需要留出项目、更多工艺与盲评设计师。[实测记录](quality/environment_loop.json)

修复版本审查问题后，用相同五份工单再次在线采样，完成 4/5。KCS 的第二份工单已给出生活水管线优先级，模型识别出正确管线，仍请求设计师确认。无人值守完成率把这次提问计为未完成。第二次的 20 次调用命中 29,568 个输入 token，未命中 6,333 个，命中率为 82.4%。两个批次使用相同工程任务，不能视作十个独立项目。[复测结果](quality/environment_loop.json)
