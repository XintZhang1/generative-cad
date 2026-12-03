# 本地显卡决策器实验

用同一个 CAD 环境和 MCP 工具，把在线决策器替换为从头训练的因果 Transformer。实验模型有 1,801,152 个参数，4 层、4 个注意力头、宽度 192、上下文 256 个压缩 token。使用 RTX 3080 10 GiB。常规补全仍使用 DeepSeek V4.1 Flash 无思考模式。[训练器](train_trace_preferences.py) · [本地推断](local_trace_decoder.py)

输入包含工单、可逆符号别名、当前特征、材料探针、所需通孔、面力结果和最近的外部诊断。模型逐 token 选指令、引用和停止标记；宿主将别名还原为设计文档的引用，将提案送回同一编译器和 OCCT。当前实验词表覆盖管穿构件、符号通孔、孔参数修订、询问和结束。标准运行可以在本地完成训练、推断和验收。

## 谁给的反馈

偏好准则和民用工单由 Codex 编写，再程序化变换符号、交换优先级并构造已选和已拒的动作。训练集有 640 个合成工单族，共 7,040 对偏好；另有 64 个合成验证族、704 对偏好。生成器隔离训练与验证的原始符号范围及优先工单文本。实际 KCS、NAPA 工单及自行车轴套单独评测，均未作为训练输入。评测与训练共享工艺、操作类别和符号编码。反馈来源是 AI，方法是监督热身和基于 AI 偏好的 DPO。[偏好准则原件](quality/trace_preferences.json)

第一组训练使用合成诊断。第二组有 1,920 对修复样本实际调用引用编译器生成拒绝原因和允许的引用，并在 DPO 中保留正确动作的监督损失。第二组 700 步监督训练用时约 11 秒，随后 160 步偏好训练用时约 3.4 秒，峰值 GPU 张量分配约 214 MiB。这些数值不含数据准备、驱动显存、进程启动或 OCCT 工具时间。

| 决策器 | 五个工程任务的多轮完成数 | 704 对留出偏好中的正确数 |
| --- | ---: | ---: |
| 第一组监督热身 | 3 | 704 |
| 第一组纯 DPO | 1 | 704 |
| 第二组编译反馈监督热身 | 4 | 689 |
| 第二组带监督损失的 DPO | 2 | 704 |
| DeepSeek V4.1 Flash 无思考，标准 MCP 工具 | 首次 5，复测 4 | 单独评测工程任务 |

五个任务包含两个船体上的四份相反工单和一个轴套。管路既要选对工单，也要通过原生几何及参数干预；轴套必须通过连通圆柱壁、实际孔径及名义面力检查。每步限一次尝试、允许重试但隐藏错误、允许重试并提供错误，三种条件下各本地模型的完成数相同。各条件都能看到采用后的几何变化。现有数据没有显示额外纠错轮提高了最终完成率。留出偏好分数较高的模型仍会选错服务或过早输出指令结束标记。上述第二组是在观察第一组失效后做的开发对照，独立项目验证仍有必要。[逐例报告和权重标识](quality/local_trace_study.json)

## 已采用的错误能否修正

在同一件轴套上，试验分别采用了三个可执行的错误前序特征。OCCT 分别测得孔径偏小、孔径偏大、孔径相符但未贯通。每组先尝试结束，让环境留下真实拒绝事件。两个对照条件看到相同的当前几何、符号和工单，使用相同的重试预算。开启反馈才向本地模型编码这条拒绝事件。

| 第二组权重 | 隐藏错误事件后完整通过 | 提供错误事件后修对几何 | 提供错误事件后完整通过 |
| --- | ---: | ---: | ---: |
| 监督训练 | 0/3 | 3/3 | 3/3 |
| 带监督损失的 DPO | 0/3 | 3/3 | 0/3 |

监督模型连续两步完成了三个案例，先把原特征改用 `$bore`，再结束。DPO 模型也把三个孔全部修好，随后都选择询问设计师。三个变体共享零件和修复算子。编码器在这里保留失败事件和通用拒绝码，几何快照已有通孔状态，因此结果只支持这个受控修复场景，尚未测出理解任意错误说明的能力。[逐件几何与动作](quality/trace_repair_probe.json)

## 复现

仓库附带完成 4/5 的监督模型。安装工程依赖后，可直接离线运行第一条命令。其余命令用于重新训练、比较偏好优化和复现实验。[监督模型权重](models/local_trace_sft.pt)

```powershell
.\.venv\Scripts\python.exe cad_next_step.py --mcp --local-checkpoint models/local_trace_sft.pt --document examples/bicycle_pivot_sleeve.json --rollout 8
.\.venv\Scripts\python.exe train_trace_preferences.py --out out/local-trace-decoder/reproduce --compiler-feedback --sft-anchor 1
.\.venv\Scripts\python.exe evaluate_trace_decoder.py --training out/local-trace-decoder/reproduce --out out/local-trace-decoder/reproduce-eval
.\.venv\Scripts\python.exe evaluate_trace_decoder.py --training out/local-trace-decoder/reproduce --repair-probe --out out/local-trace-decoder/reproduce-repair
.\.venv\Scripts\python.exe cad_next_step.py --mcp --local-checkpoint out/local-trace-decoder/reproduce/sft.pt --document examples/bicycle_pivot_sleeve.json --rollout 8
```

检查点、完整训练偏好和交互记录在运行输出目录保存。去掉 `--compiler-feedback --sft-anchor 1` 可训练第一组。设置独立输出目录可保留每次实验的原始证据。
